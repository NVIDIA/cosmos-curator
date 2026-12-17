# Curator Next: Video Transcode

`video-transcode` encodes pending fragments produced by [video-cut](curator-next-video-cut.md), uploads standalone
MP4 clips, and fills clip metadata on the existing Lance rows. Cut and producers of other nullable enrichment columns
can continue writing while transcode runs.

Checkpoint reuse, atomic enrichment, commit reconciliation, and cleanup follow the
[shared checkpoint and recovery contract](curator-next-checkpoint-recovery.md), also used by video-embed. Transcode
supplies span identity, encoding and media durability rules, and terminal clip and error-row validation; its
`bindings.py` declares them to the shared contract.

## Execution

```text
register nullable clip columns, then pin the latest Lance span table
  -> recover a saved fragment selection, or select all pending fragments
  -> native Ray checkpoint filter on span_id
  -> group remaining spans by source_id
  -> sort source groups by descending source size
  -> autoscaling download actors (0.25 CPU + one curator_io slot per actor, one in-flight task each)
  -> source bytes and span addresses through Ray's object store
  -> flat_map transcodes each source and yields individual clips from bounded FFmpeg batches
  -> independent clip uploads, dropping bytes
  -> checkpointed staged results
  -> regroup metadata by original Lance fragment
  -> validate coverage and stage column files on workers
  -> one atomic Lance column Update, including a run receipt
  -> best-effort workspace cleanup
```

Each invocation validates the span schema and adds the nullable clip fields only when none of them is present yet.
Once any clip field exists, exact schema validation requires the complete current field set. Adding the fields is a
metadata-only schema commit: it creates no placeholder column files and rewrites no span data. The invocation then
pins the latest Lance version and passes it to workers. Reads within an attempt describe one consistent snapshot.
Committed cut fragments are independently ready; a whole-table cut completion record is not required.

Every fragment in the table must have all result fields null on every row with a span ID (pending), or one valid
terminal result per such row for the requested encoding contract and media destination. A terminal result is either
complete clip metadata or a supported terminal transcode error (`no_frames`, `invalid_source`, or
`unsupported_frame_rate`) with all clip fields
null. Mixed pending and terminal rows, partially filled results, and incompatible fragments anywhere in the pinned
snapshot are rejected. New work selects all pending fragments unless `execution.max_fragments` bounds it. Saved selections follow the
[shared recovery rules](curator-next-checkpoint-recovery.md#recovery-workspaces-and-receipts), and fragment counts follow
the [shared run summary definitions](curator-next-checkpoint-recovery.md#run-summaries).
Input validation also requires globally unique span IDs; source outcomes have null span IDs and need no clips.

Source grouping happens after checkpoint filtering. A source whose spans are all durable is never downloaded.
A partially completed source is downloaded once for its remaining spans. Grouping shuffles only lightweight span
metadata using sort tasks, so shuffle actors do not hold CPU and memory reservations during transcoding.
Each source work row carries its identity, URI, byte size, and frame rate once; nested spans carry only their identity,
interval, and original Lance row address.
`execution.source_partitions` sets the target read block count used to size this sort.
Source groups are sorted by descending source size before downloading to start large sources early.
Source ID breaks size ties so equally sized sources can occupy separate sort partitions.
Each group and its downloaded source must fit on one worker. Sorted metadata blocks pass directly to downloads.
Each download actor task processes several source rows one at a time, streaming completed videos through Ray's output
blocks. Ray may buffer small videos together. A task retry can repeat downloads for multiple sources.
Download actors reserve 0.25 CPU and one `curator_io` slot from the existing per-node IO budget for their lifetime,
including while idle or backpressured. Ray Data submits at most one task per ready actor. This bounds admission as well
as execution: Ray 2.58's task-pool resource accounting does not include custom resources, so an uncapped task pool can
charge CPU and memory budgets for many submitted downloads that are still waiting for IO slots.

The shared `MediaFetch` pool starts with one actor. `execution.media_concurrency` defaults to `auto`, so late
workers can supply additional slots. A positive integer caps the pool across the job. Each actor creates a reader
for its lifetime. Ray retries work interrupted by actor loss when a replacement worker becomes available.

Uploads reserve 0.25 CPU and rely on Ray's normal backpressure. Only the transcode stage reserves
`execution.transcode_cpus`. It also reserves `execution.transcode_memory_gib` (default: 4 GiB) per task, independently of
the CPU reservation.
This replaces Ray's automatic reservation (10 GiB at five CPUs in the Curator container). The budget covers the Python
worker, source staging, and the FFmpeg subprocess; Ray accounts for object-store payloads separately. Increase it for workloads
with larger sources, higher-resolution video, or larger FFmpeg batches. It is a scheduling reservation, not a hard
process memory limit.
See the shared [IO concurrency guidance](ray-data.md#large-source-downloads-and-curator_io).

Source bytes travel with their remaining spans through Ray's object store, allowing download and transcode tasks
to run on different nodes. This uses object-store capacity for prefetched sources. Ray provides output buffering
and backpressure, while the IO-backed actor pool bounds admitted download tasks. This is not a hard memory cap:
whole-source payloads and serialization copies must still fit alongside other work on each node. Reservation-based
high-memory warnings are suppressed for these large payloads; logical memory reservations and backpressure remain enabled.
The worker releases its Python copy of the source bytes after writing the temporary source file.
The `flat_map` transcode generator retains its source file and at most one FFmpeg batch of clip files, yielding one
result dictionary at a time, a clip or a terminal error. Separate upload tasks remove bytes and restore the canonical
Arrow metadata types before metadata reaches the checkpoint sink.

The recipe reuses the shared CPU FFmpeg implementation: independently seekable multi-output encoding, optional audio
copy/AAC, and an individual-span fallback after a multi-output failure. Decoder, filter, and encoder threads are
bounded, and subprocess stdin is disconnected to prevent background-worker hangs. Source downloads use
`MediaObjectReader` with `execution.storage_attempts`, requiring a positive source size recorded by cutting.
The reader checks the store's metadata before downloading, caps accepted bytes at that recorded size, and verifies
exact length afterward. All read failures propagate without completing the source's pending spans. Every encoded
clip is probed before upload. Metadata is coalesced by a separate
streaming repartition into bounded groups before checkpoint writes.

## Identity and canonical output

- `source_id` identifies the immutable source URI under video-cut's contract.
- `span_id` is the native checkpoint ID and remains independent of encoding.
- `clip_id` hashes the span ID and versioned encoding contract.
- Media destinations are `<input.media_root>/clips/<clip_id>.mp4`. Retries replace the same destination.

The encoding contract includes encoder, `video_bitrate` (the fixed target, or the fallback under source-relative
factors), source-relative per-codec factors, audio mode, the integer-frame-rate retime switch (each source resolves
its own rate), and a behavior version. CPU and memory reservations, encoder threads,
FFmpeg batch size, checkpoint size, retries, and worker placement do not affect identity.

## Span timeline, seek, and trim

Video-cut span intervals are zero-relative to the first decoded video frame of the first video stream, not to
container time zero. A clip holds exactly its span's source frames: round each decoded presentation time to nanoseconds,
then subtract the first frame's rounded time and test `[start_ns, end_ns)`. A span with no frame start in that interval
follows the [`no_frames` failure policy](#failure-policy-and-validation). Transcoding probes the first frame's
time, the stream's time base, and its packet index once per downloaded source. The
[`probe_video`](../../../cosmos_curator/next/media/video_timeline.py) policy pins `FULL_DEMUX` for exact
presentation times. It lists every demuxed video packet that carries a presentation timestamp and a byte position,
with exact presentation times, so frame membership is exact over that representable packet set. The packet-index
source bit rate uses the same packets over the duration that `source_relative_bitrate` below defines. `AUTO` can
refuse a short MOV/MP4 header index, including one that ends before later fragments. It can also select
`FROM_HEADER` when composition offsets start after its bounded probe. Using that path's decode-order
timestamps as display times can turn a valid span into a terminal `no_frames` row and distort the measured bit rate.
For these reasons full demux is a module constant rather than a recipe setting. It adds one packet demux pass over
the staged local file, with no extra download or frame decoding for that pass.

When an MP4 declares sample byte ranges extending past EOF, `open_video_container` refuses the file during indexing
(`InvalidFrameByteRangeError`, published as `invalid_source`). Missing undeclared trailing data
(such as a fragmented MP4 cut cleanly at a fragment boundary) is not generally detectable from the staged file and
indexes only to EOF. Frame membership also assumes that each listed displayable packet decodes to one frame. The same
index supplies keyframes and the canonical source codec; see
[video-cut](curator-next-video-cut.md) for the zero. Frame times are whole time-base ticks, so each span bound moves to
the first tick whose rounded nanosecond label reaches `zero + bound`, which holds the same frames
([`SpanTimeline`](../../../cosmos_curator/next/media/spans.py)). With `start` and `end` those ticks, `keyframe` the
last keyframe presented at or before `start`, `tick` the time base, `⌊t⌋` and `⌈t⌉` the time `t` floored and rounded
up to a whole microsecond, `shift` the input shift FFmpeg adds to every timestamp (`-⌊start⌋` rounded to the nearest
tick), and `start_pts` and `end_pts` the tick numbers of `start` and `end` plus `shift`, each independently seekable
FFmpeg input and its output use:

```text
per input:  -seek_timestamp 1 -ss <⌊keyframe⌋> -itsoffset <⌊keyframe⌋ - ⌊start⌋> -t <⌈end_pts · tick⌉> [-seekable 1] [-reinit_filter:v:0 0 when integer rate] -i <source>
per output: -map i:v:0 -vf trim=start_pts=<start_pts>:end_pts=<end_pts>                                                                 -fps_mode:v passthrough -enc_time_base:v filter  (native rate)
per output: -map i:v:0 -vf trim=start_pts=<start_pts>:end_pts=<end_pts>,scale=eval=init,settb=1/<R>,setpts=N -fps_mode:v passthrough -enc_time_base:v filter -bsf:v setts=pts=PTS:dts=DTS:duration=1/(R*TB) -movie_timescale <multiple of R>  (integer rate)
```

FFmpeg's MP4 demuxer picks the seek keyframe by decode time. In an open GOP, a keyframe's leading pictures are decoded
after it but displayed before it, so `-ss <start>` at a start among them lands on that keyframe and loses them (up to
three frames per such start with FFmpeg 8.1.2 on B-frame HEVC (VideoToolbox) and MPEG-4 Part 2 sources). Seeking to
the last keyframe presented at or before `start` decodes them, and `-itsoffset <⌊keyframe⌋ - ⌊start⌋>` shifts `⌊start⌋`
to time zero, so FFmpeg still drops the frames before it and `trim` drops any between `⌊start⌋` and `start`. Copied
audio is demuxed from the seek keyframe's decode time, so a clip stores audio from before `start` that its MP4 edit
list does not present. Copied or re-encoded audio is presented from `⌊start⌋`, not from the requested span start: when
`⌊start⌋` precedes it, the clip gains the audio between them, at most about a microsecond; otherwise it loses that
audio, up to one tick. At the other boundary, `-t` bounds audio at `end`, so
audio may run up to one tick past the requested span end, and copied audio may include the packet that starts exactly at
`end`: input-side `-t` rounds up to a whole microsecond, while `trim` bounds video and `-t` bounds audio.
These audio bounds are accepted for the reason given for the integer-rate drift below.

FFmpeg parses times in microseconds, truncating toward zero, and rounds each parsed time to the nearest tick.
Truncation would move a negative seek later and lose the first frame, so the seek and the start are floored to whole
microseconds, which FFmpeg parses exactly in either sign. The input shift (`-itsoffset` minus `-ss`) is therefore
`-⌊start⌋`: it places `start` on time zero when a tick exceeds 2 µs, but less than a microsecond plus half a tick after
zero on finer time bases. `trim` therefore bounds both ends with integer ticks on the same shifted timeline as the
frames. A bound given as a time would misplace frames: when a tick is one frame period (an MP4 track timescale equal to
the frame rate), a bound less than half a tick past a frame rounds one frame early, and on a tick finer than 2 µs a
duration measured from `start` and truncated to whole microseconds can end before the span's last frame.
`-seek_timestamp 1` seeks on the stream timeline instead of adding the container start time, which is non-zero when
every stream starts late. Input-side `-t` limits demuxed media, including audio copied on the output, but measures its
duration from the first frame kept at or after time zero, so it is not an exact video bound. It is rounded up,
`⌈end_pts · tick⌉`, so FFmpeg's rounding to the nearest tick cannot end it before the last frame `trim` keeps. In both
modes `-fps_mode:v passthrough` and `-enc_time_base:v filter` write each kept frame once at its filter time, so
native-rate frames keep their source times relative to `⌊start⌋`. The physical start tick can precede the span bound
if its nanosecond label rounds up to it. In native mode the MP4 edit list floors the first frame's offset to a whole
millisecond. FFmpeg's defaults would round
frames onto the source frame-rate grid, moving them by up to half a frame interval and dropping some variable-rate
frames closer together than one grid step.

Each successfully indexed source with resolved rendition settings logs one INFO line with no URI:
`video_transcode source <source_id> has timeline_start_ns=<ns> video_codec=<codec> video_bit_rate=<bits/s> frame_rate=<fps>
display_packet_count=<count> timeline_probe_ms=<ms> video_target_bitrate=<rate> video_target_basis=<basis>`.
`video_codec` is the canonical source codec name, `video_bit_rate` is the source's measured integer bit rate in bits per
second (`None` if absent or zero), and `frame_rate` is the resolved integer output rate in fps (`None` in native mode).
The packet count is the number of indexed display packets; probe time covers the first decoded frame and full index.
`video_target_basis` is `fixed` when `source_relative_bitrate` is unset, `scaled_source_rate` when scaled from the
source's packet rate, or `fixed_fallback` when an opted-in source uses `video_bitrate` because its codec is unlisted or
its packet rate is absent or zero.

`integer_frame_rate` (default off) turns on the integer-rate output above with `R = round(r)` for a source at rate `r`.
Each input adds `-reinit_filter:v:0 0` so a mid-clip resolution change does not restart the `setpts` frame counter.
After `trim`, `scale=eval=init` keeps the initial filter dimensions when later frames change size; transcode does not
resize every clip to one target resolution. `setpts=N` writes each kept frame once at `k/R` seconds on the
`1/R` grid, and `-bsf:v setts=pts=PTS:dts=DTS:duration=1/(R*TB)` gives every video sample period `1/R`, including the
last. The MP4 movie timescale is a multiple of `R` with ticks no coarser than a millisecond, so the edit list can
represent the full `n/R` video-track duration even with reordered pictures. `clip_duration_ns` uses FFprobe's stream
duration rounded to microseconds. For constant source rate `r`, video plays `R/r` as fast and accumulates
`n * (1/r - 1/R)` seconds of source-minus-output drift over `n` frame periods. For variable-rate video, compare
each frame's source PTS relative to `⌊start⌋` with its output time `k/R`; even the first kept frame can be later
than the clip origin on the source timeline. Copied or re-encoded audio stays on that source timeline.
The drift is accepted: audio is carried as context and never aligned to the video. Native-rate output leaves audio and
video timing independent and unchanged aside from the shared seek/trim path.
For an indexed source with `N > 1` displayed frames whose start times span `E` seconds, integer mode checks `R`
against `[N/(E + L) - 1/2, N/E + 1/2]`, where `L` is the interval between the last two frame starts plus one tick.
Video-cut's FFprobe rate can describe only the first fragment of an MP4
with a `sidx`. Start times do not describe the last frame's duration, so a much longer final hold or a recorded rate
that misses a long pause can put `R` outside the range. The index's measured final-frame duration is not used for `L`
either: a long final hold would widen the range to admit a much lower rate.
See the [failure policy](#failure-policy-and-validation).
Rounding does not by itself restrict output to a small discrete rate set; video-cut `source_gates.frame_rates` selects
which sources are kept upstream using the same rounding rule.

`source_relative_bitrate` (default off) targets the source video packet rate times a factor selected by canonical codec
name. Config validation accepts only `h264`, `hevc`, `vp9`, and `av1` as map keys. Its default factors are H.264 1.0,
VP9 1.5, and AV1 2.0; a configured map replaces those defaults. An unlisted codec or a
packet rate that is null or zero uses `video_bitrate`. The measured rate is the indexed video packet bytes over the time
from the first to the last packet start plus the last start-to-start spacing, excluding audio and container overhead;
time a final frame is held beyond that spacing is not counted.
libopenh264 refuses a target above 288 Mbit/s, so a source whose scaled
target exceeds it fails its attempts like any other FFmpeg failure. The setting is part of the table's encoding
contract, so a table that can hold such a source needs `source_relative_bitrate` off from its first run.

The output is always H.264. The H.264 factor of 1.0 sets the target to the source video packet rate. VP9 and AV1 can
encode comparable quality at a lower bitrate, so their factors give the H.264 encoder more bits than the source used.
The defaults were tuned for libopenh264; the factors set bitrate targets, not quality guarantees.

Only MP4 sources are in scope today; other containers are unsupported.

These argv choices work around behaviours of the FFmpeg version `pixi.toml` pins. The paragraphs above explain each
one, and a comment marks it at its decision point in [`ffmpeg.py`](../../../cosmos_curator/next/media/ffmpeg.py).

### Clip conversion vs source filtering

[The clip conversion example](../../../examples/video-transcode-integer-fps.yaml) turns on integer frame rate and lists
the default source-relative factors explicitly. Processing reads `source_frame_rate` from the cut table as part
of `READ_COLUMNS`. Video-cut does not publish the source bitrate; `probe_video` measures it on each staged
source and supplies its canonical codec. Recipe bindings validate the full cut `SPAN_SCHEMA` on the pinned snapshot.
Video-transcode produces one terminal result for every span row it reads and does not drop sources for size or rate.
Video-cut `source_gates` and frame filters decide which sources enter the span table—for example
`frame_rates: [24, 25, 30]`, minimum 1280×720 sides, bit-rate and duration bounds, and blockiness filtering. Gates set
minimum long and short sides, while a downstream consumer may require exactly 1280×720 or 1920×1080, so a larger or
portrait source could pass gates and still be unusable without a separate resize step.

Video-transcode preserves the cut fields, row order, fragment IDs, and existing fragment boundaries. It adds
`transcode_contract_id`, `clip_id`, `clip_uri`, byte size, duration, dimensions, frame rate, optional frame count, video
codec, `transcode_error_type`, and `transcode_error_message`. A terminal result is either a success row with complete
clip fields and null error fields or a supported terminal error (`no_frames`, `invalid_source`, or
`unsupported_frame_rate`) with a nonempty
message and null clip fields. The
`transcode_` prefix keeps these enrichment outputs disjoint from video-cut's source-outcome `error_stage` and
`error_message` inputs. The exact schemas live in
[contracts.py](../../../cosmos_curator/next/recipes/video_transcode/contracts.py). Arrow field metadata records owner
`video-transcode` and field set `clip`. Added fields are nullable in the Arrow schema so the upstream producer can append
narrow span rows; a completed fragment requires one of the two terminal result forms on every non-null span ID.
Empty/error source outcomes have null span IDs and remain untouched, including in mixed fragments. Each completed
fragment retains its original span file and adds a file holding the transcode columns.
Fragment IDs and row offsets stay unchanged; the column update creates no row deletions.

All selected pending fragments are filled in one `Update` transaction under the
[shared publication and concurrency rules](curator-next-checkpoint-recovery.md#canonical-publication-and-concurrent-writers).
One logical transcode writer owns the clip columns. The transaction includes the shared recovery receipt and provenance.
Fragment values determine readiness and rerun selection; completed clips must match the requested encoding contract
and destination. A table with no spans, including one holding only empty/error source outcomes, requires no processing
or completion commit once the clip fields are registered. Appending more source outcomes leaves existing clips ready.

### Downstream clip readiness

[Recipes that validate clip readiness](curator-next-checkpoint-recovery.md#expansion-across-curator-next) check the
clip schema and read readiness from current values across the table, without requiring transcode publication history.
Each non-null `span_id` with a null `transcode_error_type` must have a globally unique non-null `clip_id`,
a non-null `clip_uri`, and a positive `clip_size_bytes`. A span with a non-null error type must have a null `clip_id`
and a nonempty `transcode_error_message`; readers do not enumerate error types. Source outcomes and terminal error
spans are excluded from clip work. The transcode write path validates the full result row; selecting ready fragments
is separate work.

## Checkpoints and recovery

`execution.rows_per_checkpoint` defaults to **1,000 spans per checkpoint group**, using the same setting name as
video-embed. It replaces the development-era `spans_per_checkpoint` and `parquet_rows_per_file` settings.
The 100,000-row fragment layout chosen by video-cut is independent: checkpoint size controls durability granularity
and fragment size controls canonical storage layout. For example, at those sizes, one million spans would yield
about 1,000 result shards and ten Lance fragments.
Incomplete write groups and other in-flight work may replay; 1,000 is not a bound on total work in flight.

The checkpoint ID is `span_id`. Staged results contain span IDs, original fragment IDs and row offsets, plus clip
metadata or a terminal transcode error. It never contains media bytes. Upload must succeed before a clip result reaches
the sink; an upload whose result was not checkpointed may repeat at the same deterministic clip destination.

The workspace is `<output.staging_root_uri>/<contract-namespace>/`. Transcode contributes its
encoding contract and media destination to the
[shared compatibility manifest](curator-next-checkpoint-recovery.md#enrichment-recovery-identity). Span inputs and
source media follow the [shared immutability requirements](curator-next-checkpoint-recovery.md#assumptions-and-guarantees).
Earlier development receipt formats and workspace layouts have no migration path.

Processing, publication, and cleanup follow the
[shared failure and recovery boundaries](curator-next-checkpoint-recovery.md#failure-and-recovery-boundaries). A retry
can rebuild publication from staged clip metadata without downloading sources or encoding checkpointed spans again.
Retain publication history for commit reconciliation; cleanup and downstream input validation use current values.

## Failure policy and validation

Each span checkpoints one terminal result, either a successful clip or a supported terminal transcode error, and
shared processing validates both forms before Ray records the span ID. When the transcode generator starts, the worker
checks its FFmpeg encoder (`ffmpeg -encoders` on a process-local cache miss) before staging or probing the source.
A missing encoder or failed encoder query stops the attempt before any source can be classified as terminal.
After staging the complete source, transcode probes its timeline. An `InvalidMediaError` from this probe is a
permanent source refusal: transcode logs one warning for the source with its pending span count and stages one
`invalid_source` result per span, with a message naming the source and refusal and all clip values null. It does not
encode or upload those spans. PyAV's typed invalid-data error is a source refusal. A missing decoder context is not:
the probe raises `ProbeError`, leaving the spans pending. Local I/O, permission errors (including from decoding),
resource failures, and unclassified errors likewise stop the attempt without completing spans.

When `integer_frame_rate` is enabled and an otherwise valid indexed source has a positive frame rate that rounds to
zero (`0 < r <= 0.5`, including ties-to-even at `0.5`) or outside its displayed frames' rate range
(see [Span timeline, seek, and trim](#span-timeline-seek-and-trim)), transcode logs one warning for the source with its
pending span count and stages one `unsupported_frame_rate` result per pending span with null clip values. It encodes
and uploads no clips. Native-rate output is unchanged. A missing recorded frame rate in integer mode, or a
scaled bit rate below 1 bit/s, still fails the attempt rather than becoming a terminal error row.

Once the source has usable rendition settings, transcode tests each span against the staged source's sorted
display-packet timeline before encoding. FFmpeg can exit successfully with a streamless MP4 for a span with no frame
start. Transcode owns this decision because it already indexes the staged source FFmpeg will read; cutting would
otherwise have to duplicate that read and know about a downstream encoding outcome.

Such a span cannot be omitted: enrichment publication requires exactly one staged result for every selected span ID,
so omission would leave its fragment pending on every rerun. Instead, transcode skips encoding and upload for that
span, logs a warning without the source URI, and stages `transcode_error_type = 'no_frames'` with the
span-relative bounds in a nonempty message. The shared run summary counts the row as a terminal error. These rows can
be found with `transcode_error_type = 'no_frames'`. A nonzero count is final under its encoding contract and reruns
reproduce it. Expected causes are an interior timestamp gap or a span starting after the last frame; each message carries
the span bounds for inspecting the source.

Terminal error rows write no clip, but which spans publish them is part of the encoding behavior: shared selection
treats a validated terminal result as complete, so the row is final under its `transcode_contract_id`. A change to
`TIMELINE_INDEX_METHOD` or `IndexedSpanTimeline.holds_frame` can change which spans publish `no_frames`; changing which probe
failures raise `InvalidMediaError` can change which spans publish `invalid_source`. `TIMELINE_INDEX_METHOD`,
`nearest_integer_frame_rate`, the rounds-to-zero rule, and `_validate_integer_frame_rate` decide which spans publish
`unsupported_frame_rate`.
The packet index and codec canonicalization also affect source-relative bitrate targets.
The encoding digest does not pin the FFmpeg or PyAV build. A change that alters clips or terminal decisions bumps
the behavior version in
[`TranscodeConfig.contract_id`](../../../cosmos_curator/next/recipes/video_transcode/config.py), which changes
`transcode_contract_id` and every derived `clip_id`. The result schema is part of the recovery manifest, which
separates workspaces and publication receipts created without the terminal fields. A table transcoded before
`transcode_error_type` and `transcode_error_message` existed is refused by transcode and recipes requiring the canonical clip schema, and
must be re-created in a new output location. Every source access failure, every source `ProbeError` or non-`InvalidMediaError`
probe failure, every invalid metadata or configuration resolution failure (outside the `unsupported_frame_rate`
integer-retime case), and every FFmpeg, clip-probe, and upload failure stops the attempt after its applicable retries
and is never marked complete or silently omitted. In particular, a clip with no video stream from a span whose packet index
says it holds a displayed frame is an index/encode contradiction: the attempt fails with the span ID and bounds rather
than classifying the span as `no_frames`.

Local tests run the shared fresh-cluster scenario: native checkpoint recovery across two fresh Ray clusters and a
disjoint schema commit, including a source spanning multiple Lance fragments, then publication through the recipe's
`run_config`. Separate tests cover actual CPU FFmpeg encoding and publication. The shared conformance
suite runs against transcode's span fixtures, covering incomplete result rejection despite a processing marker, an
ambiguous commit response, concurrent writers, and cleanup failure; recipe tests cover downstream readiness after
source-outcome appends and history pruning, empty input, and clip validation. See the
[shared validation criteria](curator-next-checkpoint-recovery.md#validation-and-adoption-criteria).
A CPU-only multi-node test checks submitted-task counts against live IO capacity, adds a late worker, removes every
worker, and finishes publication on a replacement worker.
Large-scale managed benchmarks and full Slurm worker-loss qualification have not been run for this recipe.
For fragment memory and checkpoint-index limits, see the
[shared publication sizing guidance](curator-next-checkpoint-recovery.md#publication-sizing).

## Running

```bash
cosmos-curator pipeline template video-transcode > video-transcode.yaml
cosmos-curator pipeline validate video-transcode.yaml
pixi run --as-is run-pipeline video-transcode.yaml
```

```yaml
schema_version: 1
kind: video-transcode
input:
  media_root: s3://example-bucket/curated/videos
execution:
  transcode_memory_gib: 4
  rows_per_checkpoint: 1000
```

Clips are written under `<input.media_root>/clips`. `input.spans_lance_uri` defaults to `<input.media_root>/lance`, and
`output.staging_root_uri` defaults to `<input.media_root>/staging/video-transcode`; both can be overridden. Local/shared
paths are supported for local execution and must be visible to the relevant Ray workers.

Generate a video-caption config using the same media root and canonical table after transcode completes.
