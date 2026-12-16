# Curator Next: Video Cut

[`video_cut`](../../../cosmos_curator/next/recipes/video_cut/) plans fixed-stride or TransNetV2 scene spans without creating clip media.
[`video-transcode`](curator-next-video-transcode.md) encodes those spans. Together they replace the removed
`video-split` recipe.

## Decision and rationale

The design separates source processing from tabular publication:

```text
select new sources -> probe + plan each source -> checkpointed Arrow IPC with spans[]
                   -> Arrow expansion -> packed Lance fragments -> atomic append
                   -> workspace cleanup
```

- **Separate cutting from transcoding.** Boundaries and source references can be reused across encoding choices.
- **Recover by source.** Keeping a complete source plan together avoids reconciling separate source and span progress.
- **Pack spans independently.** Checkpoint size bounds replay; Lance fragment size controls storage layout.
- **Append one finite selection.** One atomic Lance commit publishes the new spans and empty/error outcomes together,
  allowing staging to be deleted afterward while preserving earlier fragments and every source's completion.

The tradeoff is that interrupted publication rebuilds fragments from staged plans. This repeats tabular work while reusing
checkpointed source plans, avoiding a separate publication ledger. Video-cut is the reference recipe for
[shared append publication](curator-next-checkpoint-recovery.md#append-publication), which owns selection, checkpoint
scopes, publication of all source outcomes, and recovery proof. Video-cut owns discovery, source probing and planning,
its terminal-error policy, and span expansion.

## Input, identity, and output contract

Inputs are explicit MP4 sources (`input.uris`) or a recursive root (`input.root_uri`). Explicit sources can mix S3
URIs, local paths, and `file://` URIs. A root is an S3 prefix or a local directory, also accepting `file://`.
Only MP4 sources are supported, recognized by a `.mp4` key suffix in any letter case; the container itself is not
checked. An explicit URI with another suffix fails config validation, while root discovery skips such objects, so
they get no outcome row. `discovery.discover_items(config)` normalizes, sorts, and deduplicates selected URIs,
preserves literal S3 keys, and returns identified work items in `INPUT_SCHEMA`. Production and the conformance suite
use this same entry point. Each work item also carries `listed_size_bytes`, the size from the S3 listing or a local
`stat`, which only orders TransNetV2 processing. Explicit S3 URIs have none, because finding one would cost a request
per object. The invocation opens the target table and reconciles saved work
before discovery. An unfinished selection resumes without listing. For new work, listing failures propagate before
selection or Ray starts; an empty target table may already have been created. A successful empty listing selects no
work and starts no Ray.

Local paths expand `~` and resolve relative to the process working directory, including symlinks, into absolute paths.
Equivalent paths and `file://` URIs have the same source ID. Local discovery includes regular files whose resolved
paths have a case-insensitive `.mp4` suffix, matching explicit input validation. It recurses through directories without
following directory symlinks and propagates missing-root and directory access errors. Config validation and rendering
normalize paths without requiring files to exist. The driver and every worker that reads a local source must see the
same immutable file at its resolved path;
for containers or multi-node runs, mount the input directory at that path. Subsequent `video-transcode` runs also need
access to these paths. Inputs are referenced in place, so keep them available for downstream processing.

Each URI must identify immutable content. Each output is bound to one cutting contract, but its source set can grow.
Root inputs are listed when selecting new work. Sources already published are skipped before probing, including recorded
empty plans and terminal errors. Removing a source from a later input selection does not remove its existing spans.
Explicit URIs and root discovery are interchangeable when they select identical sources.

| Identity | Meaning |
| --- | --- |
| `source_id` | Hash of the normalized immutable source URI; the append work item. |
| `span_id` | Hash of source ID, first video stream (`stream_index: 0`), start, and end. |
| Cutting contract | Method, result settings, stream selection, behavior version, and (for TransNetV2) pinned model identity; the append result contract, which binds the span table. |

Span identity is independent of cutting settings. Intervals are half-open `[start_ns, end_ns)` on a video timeline
whose zero is the first decoded frame. Fixed-stride uses FFprobe's stream duration, falling back to container duration, when `source_frame_count` is present; when the probe leaves `source_frame_count` null (no declared count, or a count more than one frame below `duration * frame_rate`, such as a hybrid MP4 whose `moov` counts only its first fragment), it runs a `FULL_DEMUX` packet scan and caps the extent at the final frame's end, and a final frame that
starts at or after the probed duration is a terminal `source-decode` error. That indexed fixed-stride path calls
`next.media.spans.validate_display_extent` before planning: an empty display timeline or a first-to-last display span
greater than the probed duration is also a terminal `source-decode` error, while equality passes.
TransNetV2 ends its final scene at the same final-frame extent, capped by the probed duration.
[`next.media.spans`](../../../cosmos_curator/next/media/spans.py) defines rounding and fixed-stride tail rules.
[`video-transcode`](curator-next-video-transcode.md#span-timeline-seek-and-trim) cuts each span on the same first-frame
zero, so each clip holds exactly the span's frames.

Lance stores flat span rows and durable source outcomes. Every row carries source references and media metadata.
Span rows have a `span_id` and interval boundaries. A source without spans has one outcome row with null `span_id`,
`start_ns`, and `end_ns`; a terminal failure's outcome row also has `error_stage` and `error_message`.
[`contracts.py`](../../../cosmos_curator/next/recipes/video_cut/contracts.py) defines the schemas. Current source-ID
presence records completion even after history is pruned.

Transcode, embedding, and captioning skip outcome rows. Query `span_id IS NOT NULL` for spans or
`error_stage IS NOT NULL` for diagnostics. No append receipts or JSONL error reports are required.

One logical cutter owns source selection for each output. Transcode and other producers of nullable enrichment columns
may run concurrently. Cut only appends fragments; existing rows, fragment boundaries, and span columns are immutable.
Compaction, deletion, and overwrites are outside this contract. Execution tuning is excluded from identity and recovery
compatibility.

### Source gates, source filters and rejected sources

Each selected source ends in exactly one persisted outcome:

- **Spans:** `span_id` is set; `rejection_reason` and `error_stage` are null.
- **Empty:** `span_id`, `rejection_reason`, and `error_stage` are null.
- **Rejected:** `span_id` is null, `rejection_reason` is set, and probed media fields are retained.
- **Error:** `span_id` is null and `error_stage` is set.

TransNetV2 uses the indexed video bit-rate estimate only to evaluate `min_bit_rate_bps`; it does not carry the rate
into decoded rows, checkpoints, or Lance output. See
[Gate semantics and reason names](curator-next-filters.md#gate-semantics-and-reason-names). Fixed-stride uses its
optional index only to bound the source extent.

`filter_results` is a list of filter outcomes. A null list or a missing filter entry means "not evaluated" rather than
evidence of rejection:

- **Null list:** no filters were configured; an earlier source gate rejected the source before filtering; or a
  source-read, probe, or decode error occurred before filtering could run (`error_stage IS NOT NULL`). A
  source-decode error recorded after the filters accepted the source keeps their evaluated results.
- **Missing filter entry:** an earlier deciding filter rejected the source (when `evaluate_all: false`); or an early
  accepting decision satisfied the decision rule (for example, under `any_pass` or `at_least` when `evaluate_all: false`),
  leaving subsequent deciding filters unevaluated without rejecting the source.

Each filter entry stores its configured `name` and `kind`, nullable decision in `passed`, and source-level `score`,
which is null when the plugin measured nothing in the source. Blockiness computes that score as the weighted mean of
transient per-frame measurements and object presence as the weighted share of frames whose transient target count is
at least one, so each sampled frame has its nearest-grid weight. Aesthetic instead records the minimum per-frame
score, independent of those weights. Motion records the unweighted mean of per-frame motion over its eligible display
frames, which [motion](curator-next-filters.md#motion-cpu-frame-filter) defines. None of the filters adds frame-level
arrays to the canonical table.

Use these query boundaries:

- spans: `span_id IS NOT NULL`;
- all rejections: `rejection_reason IS NOT NULL`;
- filter rejections: `rejection_reason LIKE 'filter:%'`;
- errors: `error_stage IS NOT NULL`;
- one filter's source outcome: unnest `filter_results` and select the entry by `name`.

`filter_results` describes the whole source: every span row for one source carries the same value, while a source
without spans has one outcome row. Per-source statistics, audits, and re-thresholding must therefore select one row
per `source_id` before unnesting.

Representative rows are:

```json
{"source_id": "9f..", "span_id": "41..", "start_ns": 0, "end_ns": 4000000000, "rejection_reason": null, "filter_results": [{"name": "blockiness", "kind": "blockiness", "passed": true, "score": 0.118}, {"name": "human_presence", "kind": "object_presence", "passed": true, "score": 0.75}], "error_stage": null}
{"source_id": "e7..", "span_id": null, "source_duration_ns": 2100000000, "rejection_reason": "min_duration", "filter_results": null, "error_stage": null}
{"source_id": "5a..", "span_id": null, "source_duration_ns": 61000000000, "rejection_reason": "filter:human_presence", "filter_results": [{"name": "blockiness", "kind": "blockiness", "passed": true, "score": 0.09}, {"name": "human_presence", "kind": "object_presence", "passed": false, "score": 0.25}], "error_stage": null}
{"source_id": "0b..", "span_id": null, "source_duration_ns": null, "rejection_reason": null, "filter_results": null, "error_stage": "source-read", "error_message": "S3 source unavailable: NoSuchKey"}
```

The example uses `blockiness` and `object_presence`. `blockiness` evaluates in the CPU decode task. `object_presence` prepares frames
in that same decode and evaluates them in its own RTMDet-m GPU actor stage.

For an explicit source list, the operator generates a JSON config whose `input.uris` contains the list. When the input
is Parquet, read its legacy `clip_url` column. Normalize every URI with
`cosmos_curator.next.utils.uris.normalize_s3_uri` and refuse duplicates while generating the config, so its source
count remains equal to the list's row count. Video-cut itself deduplicates `input.uris`, so generation is the only
place a duplicate can be reported. No new generator script or input-validation behavior belongs to video-cut.
Adding a later list appends only new source identities; removing a source from a list does not remove published rows.

Source gates are configured under `source_gates` and require `split.method: transnetv2` with `split.decoder: pyav`;
validation refuses them with fixed-stride cutting or NVDEC, which have no PyAV decode task to run them. Each PyAV task
checks duration, frame rate, and resolution after the probe. For a passing source, it builds one packet index when a
bit-rate gate or source filter needs it, then checks any configured bit-rate bound before filters and decoding.
A rejected source is never decoded: it reaches the inference actor without
frames and publishes one rejected outcome row that keeps its probed media fields and names the first failing gate.
The gates are part of the cutting contract, so adding, changing, or removing a gate requires a new output location.
With neither `source_gates` nor `source_filters`, the cutting contract is the split's alone; each configured block
extends it only with that block's shared contract.
[Curator Next: Filters](curator-next-filters.md) defines the gate semantics, their configuration, and the reason
names.

Frame filters are configured under `source_filters` and have the same PyAV TransNetV2 requirement. Video-cut reuses
the sensor library's presentation index after a source passes its source gates, then offers selected
native-resolution frames to the shared collector inside its existing decode loop before resizing those frames for
TransNetV2. The `blockiness` plugin keeps only a score and dimensions per selected frame. The `object_presence` plugin
prepares its RTMDet-m input there and carries those frames through one transient Arrow column to its GPU stage. Neither
path decodes the source twice. After any configured bit-rate gate passes, collector construction validates the display
extent before planning any filter samples.

Filters run in configuration order under `all_pass`, `any_pass`, or `at_least`. A deciding failure can reject early;
`evaluate_all: true` records every result instead. A filter without its threshold is score-only: it records a null
`passed` value and cannot reject. Each configured filter and decision setting belongs to the cutting contract, so
adding, removing, renaming, reordering, or retuning filters requires a new output location. On filter rejection,
the inference actor publishes one rejected outcome with its `filter_results` without running the model; sources
rejected in the CPU decode task reach it without frames.
[Curator Next: Filters](curator-next-filters.md) defines sampling, decision, result, blockiness, object-presence, and
GPU-stage semantics.

## Execution and recovery

Selection, resumption, `execution.max_items`, history pruning, and cleanup follow
[shared append publication](curator-next-checkpoint-recovery.md#append-publication). By default, each invocation
selects and publishes every pending source; set `execution.max_items` to publish fewer per invocation, and rerun while
`remaining_items` is nonzero or null. A resumed selection skips source discovery and reports null input and remaining
counts; the following invocation discovers any new work. Each table and cutting contract reuses one fixed workspace.
Cleanup must succeed before a new selection starts; a cleanup failure leaves already-published results valid.
This section describes what video-cut adds.

Both cutting methods read the selected sources through the shared processing scope, one source per read block, so
native checkpoint filtering skips completed sources before media access, each probe or download task handles one
source, and a task retry repeats only that source. Both emit one canonical `SOURCE_SCHEMA` row per source. TransNetV2
starts the largest listed sources first, so long sources do not trail the end of a run, and runs at most 64 of its
one-source read tasks at once, so they leave the CPUs to decoding at startup. `ProcessingScope.selected_items` is the
frozen append selection count. On resume, checkpoint filtering may remove completed sources, so that count remains a
safe upper bound on pending work. Each method
owns its execution graph and uses the shared media reader in
[`media_reader.py`](../../../cosmos_curator/next/utils/media_reader.py):

```text
fixed-stride: one task per source: probe -> FULL_DEMUX packet index only if source_frame_count is null -> plan
transnetv2:   download -> probe -> [FULL_DEMUX packet index (PyAV, only with a bit-rate gate or source filters)]
                       -> decode (CPU, or NVDEC on the GPU actor) -> inference + plan
```

TransNetV2 runs the full packet index after probe-metadata gates only when a bit-rate gate or source filter reads it.
NVDEC accepts neither, so it never indexes. Without the index, the decoder alone decides whether a source is usable:
a source this index would refuse can yield spans if the decoder can read it. With a bit-rate gate or source filters,
the same index refusal is a terminal `source-decode` error.
The [shared packet indexer](../../../cosmos_curator/next/media/packet_index.py) reads the staged local file, adding no
remote read or pixel decode.

Fixed-stride probes local inputs in place, while S3 inputs normally finish through remote probing. An inconclusive
remote probe, or a null `source_frame_count` that needs a packet scan, streams the source to a temporary file in the same task.
Source bytes never enter Ray, and the task's
CPU reservation bounds concurrency, including rare fallback downloads. It needs no `curator_io` resources or actor
pool. If many sources require fallback, increase `execution.fixed_stride.probe_cpus` to reduce concurrent disk and
network use.

TransNetV2 needs every source's frames, so its download actors read local files or S3 objects and pass encoded bytes
through Ray to decoding. Each actor reserves one `curator_io` slot and defaults to 0.25 CPU, following the
[large-download guidance](ray-data.md#large-source-downloads-and-curator_io). The shared `MediaFetch` pool grows as workers join when
`execution.media_concurrency` is `auto`. A positive integer caps concurrent TransNetV2 source downloads across the job.

Native checkpoints use `source_id` and advance in groups controlled by `rows_per_checkpoint`. Both methods default
to 1,000 source plans per file. Lower this setting to reduce replay at the cost of more checkpoint writes; setting it
to one gives single-source durability. An unfinished group and other in-flight sources can replay. Completed plans
contain no frames or encoded bytes.

Publication expands the source plans with Arrow and packs spans and source outcomes across source boundaries into Lance fragments
controlled by `rows_per_fragment`. Previous fragments are never repacked, including an earlier run's partially filled
final fragment. Every committed fragment is ready for transcode; there is no whole-table completion gate. An empty
table can coexist with an active cut run. Append preserves enrichment columns, and newly appended narrow span rows read
those nullable columns as null.

To append or resume cutting, use an output with the current producer binding and leading span fields. A table from an
earlier format with a missing binding, missing required fields, or the former bit-rate column within that prefix is
rejected at open; cut into a new output location. The checkpoint workspace also includes the input, staged result,
and output schemas in its identity, so a new cut cannot resume an earlier schema's staged plans.

Transcode requires the current span fields by name; caption, embedding, and clip scores require `CLIP_SCHEMA`, and
`video-decide` requires that schema plus the caption fields. An extra bit-rate column alone does not prevent these
recipes from using an earlier table if the required fields and other input checks pass. Input validation does not
backfill missing fields.
Publishing a new cut table leaves the original table unchanged and does not carry over enrichments, so rerun the
downstream recipes the new table needs.

The fixed-stride method has completed a managed Ray run on Slurm. Failure recovery is tested locally with synthetic
probe metadata, through the shared append conformance suite and the fresh-cluster scenario, which runs for both methods.

### TransNetV2 execution

`split.method: transnetv2` defaults to PyAV preprocessing (`split.decoder: pyav`), with separate CPU decoding
and GPU inference stages:

```text
checkpoint-filtered source blocks -> download actors (curator_io)
  -> encoded bytes through Ray -> CPU tasks: cheap source gates, [packet index], [bit-rate gate],
       one PyAV decode (CPU filters + GPU-filter preparation + TransNetV2 resize)
  -> one GPU actor stage per configured GPU filter
  -> decoded_frames and source metadata through Ray -> GPU actors: TransNetV2 inference
  -> one complete source plan -> checkpointed Arrow IPC -> shared Lance append
```

PyAV decode tasks default to 1 CPU (`execution.transnetv2.cpus`) and 2 GiB of host memory (`memory_gib`), with one
decoder thread; on GB200 nodes, three-thread tasks kept only about 2.5 of their 3 CPUs busy. A source expected to run
longer than 20,000 frames per thread decodes on more threads, up to eight, beyond its reservation, and resizes frames
on a helper thread so the decoder stays fed. Largest-first order starts these few sources early. Inference actors use
1 CPU (`inference_cpus`), 0.25 GPU (`gpus`), and 2 GiB of host memory (`inference_memory_gib`). Their pool defaults to
`inference_concurrency: auto`: queued selected-source work and available resources drive scaling, up to one actor per
selected source. A positive integer can lower that ceiling. Each actor accepts a second source while it infers one,
allowing Ray to prefetch the next source's frames; model calls remain serial within each actor. The different resource
requests keep Ray from fusing decoding back into inference, so CPU decode concurrency can grow independently of the
model pool.

The plan sets `op_resource_reservation_ratio` to zero on its Ray Data context. Ray Data otherwise reserves an even
slice of half the cluster for every operator, and the checkpoint writer's repartition and write steps, which never
use more than a CPU, kept CPUs that decoding needed. Decoding then stayed near 60% of the cluster.

Each GPU filter has a separate entry under `execution.source_filters` keyed by its configured filter name. Its actor
defaults to 0.25 GPU, 1 CPU, 2 GiB of base host memory, `concurrency: auto`, and batches 8 prepared frames per model
call. Auto caps each filter pool at one actor per selected source; an integer lowers that ceiling. These are execution
settings and do not enter the cutting contract. Each actor admits a second source while evaluating one so Ray can
prefetch that source's prepared payload; model calls remain serial within the actor. Video-cut adds the worst-case
prepared-frame payload to the
decode task's memory request; it does not repeat that charge in the GPU actor's base-memory reservation.
`FilterBlockConfig.max_gpu_prepared_bytes` takes the maximum duration in integer nanoseconds; see
[Stage topology](curator-next-filters.md#stage-topology) for the reservation formula. Ray's `memory=` request is a
scheduling hint, not a hard cap.

The planner converts only source metadata to Python and checks for errors, existing rejections, and the combined
filter decision before reading `decoded_frames`. A late filter rejection can still carry a non-null payload;
the planner never reads it. An accepted row's pixels are viewed directly from its Arrow buffer. A missing payload
on an accepted row is an internal error, not a media verdict.

For how the duration limit bounds prepared payloads, whose size grows with source duration, see
[Stage topology](curator-next-filters.md#stage-topology).

Set `split.decoder: nvdec` to opt into GPU preprocessing. Encoded bytes flow directly from download actors to GPU
actors, where NVDEC decoding and inference share the same actor and GPU reservation. The actor's host memory
reservation is the sum of `memory_gib` and `inference_memory_gib` (4 GiB by default). PyNvVideoCodec decodes in
presentation order and CV-CUDA performs antialiased linear resizing to 48x27 RGB. Full-resolution frames stay on the
GPU; only the tiny resized frames return to host memory for common windowing. The actor passes those frames and their
timestamps directly to the planner as `DecodedFrames`, without Arrow packing. NVDEC requires supported NVIDIA decoding
hardware. Unclassified decoder/CUDA failures propagate.

Both backends use an inference actor pool that can grow with available resources, including late workers, up to the
selection-derived or configured ceiling. The actor autoscaling threshold is 1.0 for the media plan.

NVDEC uses native demuxer timestamps, including variable cadence, and drains delayed B-frames at end of input.
Its color conversion and resizing differ from PyAV, so decoder selection belongs to the cutting contract.
Switching decoders requires a separate `output.media_root`; PyAV checkpoints and published spans are not reused for NVDEC.
To resume existing NVDEC output, keep `split.decoder: nvdec` explicit. PyAV is the default based on the managed Slurm
comparison below; NVDEC remains opt-in while throughput and output quality are evaluated further.

The shared download-autoscaling utility cancels surplus pending IO actors that would otherwise prevent Ray 2.58 from
scaling down an idle download pool, preserving normal cooldown and scale-up.

Each inference actor loads the pinned FP32 PyTorch TransNetV2 checkpoint once. The driver checks that the checkpoint
file exists when constructing the processing plan, and every new actor checks before loading it. A valid processing
completion marker skips this preflight and all inference setup, so publication can finish without mounted weights.
Staging must supply the revision in
`configs/all_models.json` and keep the weights immutable across runs; video-cut does not verify their checksum.
The checkpoint comes from the registry's runtime model directory:
`/config/models/Sn4kehead/TransNetV2/transnetv2-pytorch-weights.pth`. Local Docker and managed Slurm launches mount the
workspace at `/config`. To use another host model directory, mount it at `/config/models` in the driver and all worker
containers, including replacement nodes. For local launch, use `--extra-volumes /data/models:/config/models:ro`.
The host directory must contain `Sn4kehead/TransNetV2/transnetv2-pytorch-weights.pth`. No model download runs as part of
cutting. The registered model ID, revision, and precision are part of the cutting contract; host mount locations and
resource/batch settings are not.

With PyAV, each CPU decode task writes a temporary source file, probes it, and indexes it as described above,
demuxing every video packet once when indexing is needed. The task then
decodes the first video stream at its native cadence. Selected native frames are prepared for filters before TransNetV2
resizing; blockiness and motion retain scalar measurements only, while each
GPU plugin gets a separate transient `large_binary`-backed Arrow frame column. Resizing reuses one single-threaded
scaler per source. A GPU filter reconstructs its prepared tensors as NumPy views over the transported child buffer,
drops its own column, and nulls unnecessary later filter columns. The nullable `decoded_frames` Arrow column uses
the shared [`DecodedFrames`](../../../cosmos_curator/next/media/decoded_frames.py) struct to carry 48x27 RGB uint8
frames and int64 nanosecond timestamps alongside probed media fields and filter results. A source that ends in
the CPU task with an error or rejection has a null payload. Encoded source bytes stop at the decode stage.
These transient buffers are never part of the durable source-result schema.

Object presence uses the official RTMDet-m COCO checkpoint staged under
`/config/models/rtmdet_m_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth`. The driver verifies the pinned
SHA-256 before building distributed stages, and each actor verifies and loads through the same open checkpoint handle.
`model-download` does not fetch this file; the operator stages it explicitly. A missing or wrong checkpoint, model
setup failure, plugin exception, or GPU failure propagates and does not become a rejected or terminal media row.
Presentation timestamps are normalized to the first decoded frame,
so variable-frame-rate input does not rely on average-FPS arithmetic. Missing/non-increasing timestamps or timestamps
outside the probed duration produce terminal media errors. When filtering, collector construction refuses an empty
display timeline or one whose indexed first-to-last span exceeds the probed duration before it plans samples or the
decode begins. An indexed sampled PTS that the decoder does not produce is also a terminal `source-decode` media error.
During packet indexing, only typed media refusals become terminal `source-decode` errors; any other indexing error
stops the run. A filter grid whose rounded timestamps collide or leave the signed int64 nanosecond range becomes an
`UnsupportedMediaError` at the same `source-decode` stage. Sources must fit in worker memory and temporary storage;
the memory reservation is not a hard cap. Encoded bytes and decoded frames occupy Ray object-store memory at their
respective stage boundaries, with Ray's normal backpressure bounding queued work. Source plans and checkpoints retain
the same cutting contract; changing these execution settings does not invalidate existing progress.

Inference uses 100-frame windows with a 50-frame stride, repeating edge frames for padding and retaining only each
window's central 50 predictions. `window_batch_size` controls the number of windows per model call. It defaults to 16:
on a GB200, one window per call took 4.6 ms per window and 16 took about 1 ms.
Windowing and inference live in `cosmos_curator.models.transnetv2` and are shared with the legacy splitters, which now
also repeat the last frame to pad their final windows. This corrects their missing end padding and can change legacy
predictions near the end of a source.
Predictions strictly above `split.threshold` identify transition frames. Consecutive non-transition frames form scenes;
transition runs are omitted, a source without transitions forms one scene, and an all-transition source has no spans.
Long scenes are tiled into `max_duration_s` spans, and scenes/tails shorter than `min_duration_s` are dropped. The final
scene includes the last frame and ends at its decoded end, capped by the probed source duration. There is no extra
boundary crop or frame-count minimum. These semantics are versioned independently of the legacy splitter.

The checkpoint uses FP32 weights. In the GB200 runtime below, PyTorch enables TF32 for cuDNN convolutions and disables
it for CUDA matrix multiplication. A small change in a predicted score near `split.threshold` can flip a frame's
transition decision. That can split or merge scenes or put a scene below the minimum duration.

In a 22,067-source Lustre benchmark, 16 of 22,051 successfully processed sources had different cuts between the
original and tuned runs. Seven changed span count and nine changed only boundaries. One span start moved by 1.53 s,
and another source's 39.76 s span split in two. All 16 source error outcomes matched.

A GB200 replay decoded each of those 16 videos once and kept the runtime's TF32 defaults.
One window per model call reproduced every original interval, and 16 windows per call reproduced every tuned interval.
In each video, one frame crossed the 0.4 threshold. Repeating the one-window pass gave identical scores. For example,
at 112.8 s in one affected video, the score was 0.399996 with one window and 0.400005 with 16. At one window,
changing only the matrix multiplication setting to TF32 raised the score to 0.400051.

With both TF32 controls disabled, an earlier replay produced identical spans at both batch sizes on these 16 videos.
A separate single-video benchmark at 16 windows per call measured 0.98 ms per window with both controls enabled and
5.96 ms with both disabled.

Inference failures never become successful empty plans. If NVDEC selects a different video stream from the required
first video stream, the source receives a terminal `source-decode` error. Rerun those sources with
`split.decoder: pyav` and a fresh output location.

A CPU Ray integration test exercises the separate decode and inference boundary with a deterministic CPU model and
terminal missing/invalid-source outcomes; the shared fresh-cluster scenario covers source checkpoints across an
interrupted run and Lance publication. A focused Ray integration test collects a real shared GPU-filter stage with a
deterministic object-presence runtime. A unit test sends a PyAV-decoded source through the same stage with a stub
aesthetic model. The TransNetV2 GPU test
[`test_transnetv2_gpu.py`](../../../tests/cosmos_curator/next/recipes/video_cut/test_transnetv2_gpu.py) runs the
planner's default PyAV path with the staged checkpoint on a synthetic source holding two 3 s scenes and requires a
scene boundary within 0.2 s of the cut. Stage the checkpoint in the runtime container with
`pixi run --as-is model-download --models transnetv2`. That test is
env-marked, so default test runs deselect it; it runs in the `default` environment's `gpu-test` task, launched as in
[Model and Stage Tests](../../developer-guide.md#model-and-stage-tests). Both backends completed the managed Slurm runs
below; qualification for changes in worker membership and worker loss remains outstanding.

The NVDEC prototype was compared locally with three 720p H.264 videos totaling 22,254 frames. Native timestamps and
thresholded transition decisions matched PyAV for these samples, while antialiased GPU preprocessing was 2.4–3.7 times
faster than three-thread CPU preprocessing. Pixels were not identical; these measurements do not establish output
equivalence or end-to-end distributed throughput. GPU tests cover variable cadence and B-frame draining. A local Ray/GPU
smoke run with the pinned checkpoint processed two sources and a terminal missing-source outcome, published 11 spans,
and reused all three source checkpoints.

#### Managed Slurm comparison (2026-09-28)

An earlier benchmark run processed 22,067 S3 sources on a managed Slurm cluster with 10 worker nodes and four GB200
GPUs per worker (40 GPUs total). Both configurations used `execution.transnetv2.gpus: 1.0` and `window_batch_size: 2`;
these measurements predate the current decode and inference defaults.

| Decoder | Pipeline runtime | Slurm wall time | Published spans | Source errors |
| --- | ---: | ---: | ---: | ---: |
| PyAV | 14m27s | 16m24s | 546,179 | 16 |
| NVDEC | 26m58s | 28m50s | 546,023 | 16 |

Pipeline runtime runs from the logged pipeline command launch to the final result summary, including Lance publication.
Slurm wall time includes cluster startup and shutdown. Both runs exited successfully.

Both runs recorded the same 16 sources with non-increasing decoded timestamps. Both produced spans for the same
22,029 sources, with no duplicate, nonpositive, or overlapping intervals. Of those sources, 16,476 have identical
intervals and 5,553 (25.2%) differ in boundaries or counts; 1,578 have different span counts. The net difference of
156 spans therefore does not establish equivalent output. These results support PyAV as the default while NVDEC
remains an explicit choice with a separate cutting contract. GPU sharing, larger inference batches, and keeping
resized frames on the GPU are follow-up performance experiments; visual checks of differing cuts remain outstanding.

#### Managed Slurm tuning (2026-11-20)

On a managed Slurm cluster with a head and ten worker nodes with four GB200 GPUs each (1,584 CPUs and 44 GPUs in all),
PyAV cut the same 22,067 sources (994 GB, 179 million frames) from Lustre, with all nodes present from the start. The
processing phase took 825 seconds before tuning and about 600 seconds after it. Run-to-run variation was about 5%.

| Change | Processing |
| --- | ---: |
| Before tuning | 825 s |
| Shared CPU pool, bounded reads, 16 windows per inference call | 723 s |
| One decoder thread per CPU, more threads for long sources, two sources per inference actor | 617 s |
| Largest sources first | 606 s, 602 s |

With the same logging, the round-4 largest-first plan spent 602 seconds processing and finished in 638 seconds after
all nodes were ready. The plan with the later scheduling and frame-transfer changes spent 650 seconds processing and
finished in 674 seconds. The final implementation combines the round-4 processing plan with a faster local scan
that reduced selection from about 20 seconds to a few seconds in separate runs.

## Media access and failure policy

Fixed-stride probes local files directly without copying or deleting them. For S3, it starts by letting FFprobe read
a presigned URL, using HTTP ranges where possible. A source the remote probe cannot settle is downloaded in full
and probed locally in the same task, which decides whether it is
unusable. There is no probe-mode setting. The task reserves `execution.fixed_stride.probe_cpus` (0.25 by default)
through probing, any fallback download, and planning. The selection read reserves the same CPUs and sets no other
remote args, so Ray runs each source's read and probe as one task.
`execution.probe_timeout_s` is shared by both cutters. Signed URLs are never persisted, and avoiding a full-object
transfer is not guaranteed.

Both methods use [`MediaObjectReader`](../../../cosmos_curator/next/utils/media_reader.py) for local access and full
downloads. Fixed-stride borrows the original local file or a temporary download; TransNetV2 reads encoded bytes.
Specialized remote probes use the reader's shared error classifier. `execution.media_attempts` defaults to three
attempts for transient download
failures. `execution.source_max_bytes` defaults to 8 GiB to bound accepted full-source reads/downloads, including
TransNetV2's local reads. This is an operational guard, not a benchmark-derived memory budget: tune it alongside IO
concurrency and available worker memory/disk. Exceeding it fails the attempt without a terminal source row; raise it to resume.
Fixed-stride's local probes and successful remote probes need no full download and are unaffected by that limit unless
the probe leaves `source_frame_count` null and requires a packet scan.
Input storage is assumed immutable.

- **Terminal errors:** missing/empty local files, local paths that are not regular files, missing or archived objects
  (`NoSuchKey`, `NoSuchObject`, `InvalidObjectState`, or a bare 404 whose bucket exists), unsupported media after a
  successful read, local FFprobe failures explicitly reporting
  `AVERROR_INVALIDDATA`, typed packet-indexing media refusals (any other indexing error stops the run), and for
  TransNetV2, recognized invalid decoded media. These are
  checkpointed and skipped on
  later runs; retrying them requires a fresh output. A nonzero probe exit alone does not establish a terminal media
  problem.
- **Retryable failures:** other storage failures, which describe the environment or a transient condition: missing
  buckets, credentials, permissions such as `AccessDenied`, endpoints, and throttling. Missing tools, local probe
  timeouts, process termination, unclassified probe or decoding failures, model setup, CUDA, and unexpected errors are
  retryable too. These propagate without terminal checkpoints, and the saved selection resumes once the cause is
  fixed. Inconclusive probes receive up to three Ray map retries; exhaustion fails the attempt without publishing
  completion.

A HEAD 403 or a failed bucket-visibility check never becomes a missing-object row. Named missing/archived errors
need no bucket probe. Systemic failures stop immediately; transient failures receive the reader's bounded retries
and then Ray map retries. Already-published terminal outcomes are not reclassified by this change.

Terminal errors are published in the same Lance append as successful and empty outcomes, with their `source_id`,
`source_uri`, `error_stage`, and `error_message`. The [shared summary](curator-next-checkpoint-recovery.md#run-summaries)
counts newly published rows (including outcomes) and terminal errors. Video-cut also reports the table's
`spans_lance_uri` and `spans_lance_version`. Summaries use the invocation's counters without scanning the accumulated
table for a cumulative span count.

## Running

Generate an editable config and run it in the runtime environment:

```bash
cosmos-curator pipeline template video-cut > video-cut.yaml
cosmos-curator pipeline validate video-cut.yaml
pixi run --as-is run-pipeline video-cut.yaml
```

A minimal config is:

```yaml
schema_version: 1
kind: video-cut
input:
  uris: [s3://example-bucket/raw/example.mp4]
output:
  media_root: s3://example-bucket/curated/video-cut
```

For recursive discovery, replace `input.uris` with `input.root_uri: s3://example-bucket/raw/`.
For local inputs and outputs, use:

```yaml
schema_version: 1
kind: video-cut
input:
  root_uri: /data/videos
  # Or: uris: [/data/videos/example.mp4, file:///data/videos/another.mp4]
output:
  media_root: /data/curated/video-cut
```

Output paths default to `<media_root>/lance` and `<media_root>/staging/video-cut`, with overrides through
`output.spans_lance_uri` and `output.staging_root_uri`.

Defaults are ten-second spans at ten-second strides, retaining tails of at least two seconds.
`cosmos-curator pipeline schema video-cut` describes the settings for each cutting method.
Config validation and rendering perform no source discovery.

Outputs may use S3 or local/shared paths accessible to every Ray process. Workers require FFprobe.

For TransNetV2, replace `split` and stage the checkpoint under `/config/models`:

```yaml
split:
  method: transnetv2
  decoder: pyav  # Default; opt into nvdec with a separate output.media_root.
  threshold: 0.4
  min_duration_s: 2.0
  max_duration_s: 60.0
source_filters:
  decision: all_pass
  evaluate_all: false
  filters:
    - kind: blockiness
      name: blockiness
      sample_fps: 0.2
      min_samples: 4
      # Omit max_score to record scores without rejecting sources.
      max_score: 0.3
execution:
  transnetv2:
    cpus: 1
    memory_gib: 2.0
    gpus: 0.25
    inference_concurrency: auto
    inference_cpus: 1.0
    inference_memory_gib: 2.0
    window_batch_size: 16
```

To add object presence, append an `object_presence` entry with a unique name, one or more COCO `classes`, and an
explicit `min_score`. Omit `min_ratio` for a score-only calibration table, normally with `evaluate_all: true`; after
reviewing persisted scores, create a new output location with the selected `min_ratio`. No object-presence
threshold ships as a default; `min_score` must still be at least RTMDet's fixed `0.001` postprocessing cutoff, because
the detector discards scores at or below that value before the filter runs. Override that GPU actor's defaults by adding
`execution.source_filters.<filter name>.{gpus,concurrency,cpus,memory_gib,batch_size}`.
A GPU filter requires an explicit
[`source_gates.max_duration_s`](curator-next-filters.md#configuration); config validation refuses the configuration
when that gate is unset, and sources longer than the configured maximum are published as `max_duration` rejections.

Use a separate output location when changing methods or cutting settings. A Lance table is bound to one cutting
contract, while more sources can be appended under that same contract. TransNetV2 requires the default runtime's CUDA,
PyTorch, PyAV, and FFprobe dependencies, plus PyNvVideoCodec and CV-CUDA when opting into NVDEC.
