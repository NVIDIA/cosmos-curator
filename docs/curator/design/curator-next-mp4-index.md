# Curator Next: MP4 Index

[`mp4-index`](../../../cosmos_curator/next/recipes/mp4_index/) discovers MP4 video files (S3, local, or
`file://`) and indexes them directly, without consuming another recipe's output -- there is no upstream
recipe that already knows where these videos live. Box parsing is
[a separate Sensor Library component](sensor-library-mp4-parsing.md); this recipe owns discovery,
extraction orchestration, and publication only.

## Decision and rationale

- **Container kind is declared per run, not detected per video.** A real `moov` can carry a genuine
  `mvex` child without the file actually being fragmented (measured against production data), so byte
  presence alone is not a safe per-video signal. A wrong declaration is not a clean per-video error: a
  fragmented walk over a non-fragmented file buffers unboundedly past `mdat`. Per-file detection is
  tracked separately; an earlier attempt against real corpus data surfaced complications needing
  dedicated investigation, not a quick fix folded into this recipe.
- **Each video's index is one self-contained artifact.** A single-row Arrow IPC file holds the
  metadata, frame index, `moov`, every `moof`, and the source identity it describes, placed by the
  source's path (see "Index artifacts"). `manifest.lance` holds identity, summaries, and the
  artifact's `index_location`, so row size does not grow with duration. `session_camera_id` remains
  a queryable logical key; this recipe continues to refuse ambiguous ownership of one session/camera
  across videos.
- **PyAV builds the frame index from the extracted boxes.** Every sample field comes from libav's
  reading of the `moov`/`moof` boxes alone, so indexing never reads media. When an extension decodes UUID boxes, the box walker indexes the video instead, and the
  contract id records which indexer ran. The published schema does not depend on it. See
  "Frame indexing" below.
- **Extraction-affecting settings are hashed into one contract id**, stamped on every manifest row and
  checked whole-table before reconciliation starts -- refusing a run against a stale-contract table
  rather than silently skipping or reprocessing it.

## Input, identity, and output contract

`input` specifies `uris` (an explicit list, taken verbatim -- no listing, no `limit`) xor
`path_prefix`+`globs` (scanned recursively). `file://` is normalized to a bare local path at config
resolution; discovery and extraction only ever see `s3://` or a plain local path.

`path_prefix` discovery assumes many session "directories", each independently listable, with
video files at arbitrary depth within one. A single recursive listing across the whole prefix
would walk that as one long serial chain of round trips before a single video is even touched, so
over `s3://` the session level is listed first (one cheap call) and each session's own subtree is
walked concurrently -- capped at 8 workers, measured against a real ~10,000-session bucket: 32
concurrent listings produced a `429` (Too Many Requests), 8 completed cleanly. Every other backend
falls back to a single full listing.

| Identity | Meaning |
| --- | --- |
| `video_id` | Hash of the normalized `media_location`. |
| `session_camera_id` | Hash of `(source_session_id, camera_key)`, derived from `media_location`'s path `execution.session_id_path_depth` directories up (default 2). Two distinct `video_id`s deriving the same `session_camera_id` refuse the whole run upfront (`SessionCameraIdCollisionError`), before any Ray dispatch. Consumers can query this logical key in Lance. |
| `extraction_contract_id` | Hash of `{kind, format_version, extraction_version, indexer, container_kind, session_id_path_depth}` -- see "Reconciliation" below. |

One row per video in `manifest.lance`
([`VIDEO_MANIFEST_SCHEMA`](../../../cosmos_curator/next/recipes/mp4_index/contracts.py)):

The record schema version is 10. Version 9 stored `metadata`, `frames`, and `moov`/`moof` sidecar
locations in each row instead of `index_location`. Older manifests require rebuilding into a fresh
output dataset; readers refuse them. Their `moov`/`moof` sidecars are not reused.

| Field | Nullable | Notes |
| --- | --- | --- |
| `video_id`, `media_location`, `media_size_bytes` | no | |
| `source_session_id`, `camera_key` | no | |
| `source_width`, `source_height`, `source_frame_rate`, `source_frame_count`, `source_duration_ns`, `source_video_codec` | no | Summary fields derived from the artifact's metadata, named to match `video_cut`. |
| `index_location` | no | The video's index artifact (see "Index artifacts"); how every consumer finds it. |
| `container_kind` | no | `"fragmented"`/`"nonfragmented"`, this video's own declared run shape. |
| `record_schema_version`, `extraction_contract_id` | no | See "Reconciliation" below. |

`video_id` presence is the single source of truth for "already indexed." A worker writes the
video's artifact atomically before returning its row, then stages rows as Lance fragments; the
driver receives only fragment descriptors, counts, and failures, and appends each fragment
atomically. A row is visible only after its artifact is durable. Uncommitted work reuses an
artifact already written for it (see "Reconciliation, artifact reuse, and failure policy").

Extraction actors construct frame columns directly from NumPy arrays. Publication batches retain
the existing default of 1,000 videos; tune `execution.videos_per_fragment` and actor memory for the
corpus. One complete video index must fit in an actor's memory.

The custom box parser receives the actual source size from storage and rejects compact
sample-count claims that cannot fit in it; see
[`file_size`](sensor-library-mp4-parsing.md#parsing-inputs-and-results). Large files still
require memory for the complete index.

`Mp4IndexLookup` owns manifest opening, source-location normalization, source-size checks, and
artifact reads, with the credentials the manifest was opened with (a recipe `storage_profile`, or
the CLI's S3 profile and endpoint). Consumers requiring indexed input use `open_required()` and
`require_index_for()`; missing, ambiguous, stale, or invalid records or artifacts raise. Consumers
that decode use `require_indexed_video_for()`, which returns the sensor library's `IndexedVideo`
(frame index, metadata, and `moov`) from `cosmos_curator.sensors`, the record `index_video()` builds
from a source. Consumers bind it to an `Mp4Index` with declared time axes and pass it to `Mp4Container`;
its packet producer reads indexed byte ranges for decoding. Optional consumers use `open()` and `index_for()` to retain
their fallback behavior: a missing or corrupt artifact is a miss, like a stale row, while an error
reaching it (permissions, throttling, credentials) propagates, so data-integrity reports the stream
as unreachable rather than as a finding. Timestamp selection belongs
to the consumer: multimodal splitting uses each camera's configured `time_axis` and requires a complete,
nondecreasing timeline. Data-integrity takes the first complete field in `camera_alignment_fields`
(`mp4_index.timestamp_field_selection`) and reports ordering violations through its existing sensor.
Its recipe boundary adapts the returned index to the legacy sensor's types.

The ordinary `mp4-index` recipe leaves EOF/SOF/MOE fields null. Extensions can supply timing
columns within the fixed shared frame schema; recorder-specific requirements and sentinel
normalization belong in the extension. The shared reader preserves partially missing timing as
masked `int64` arrays (`True` marks missing timing), fully populated columns as ordinary NumPy
arrays, and entirely missing columns as `None`. The sensor library checks dtype and frame count
without requiring EOF when SOF or MOE is present.

### Index artifacts

[`sensors/containers/mp4/index_artifact.py`](../../../cosmos_curator/sensors/containers/mp4/index_artifact.py)
defines the artifact and reads and writes it from bytes or a binary stream only. One row:

| Column | Notes |
| --- | --- |
| `metadata` | Every `VIDEO_METADATA_SCHEMA` field, including `track_id`, time base, extradata, `elst_bytes`, and `ftyp_bytes` (null when the source has no top-level `ftyp` ahead of `moov`). |
| `moov_bytes`, `moofs` | The source's `moov`, and every `moof` with its source offset (empty when nonfragmented). |
| `frames` | Large list of non-null `FRAME_INDEX_SCHEMA` structs, in decode order. Composition offsets may be all null when absent from the source. EOF/SOF/MOE timestamps are nullable int64 nanoseconds. |
| `media_location`, `media_size_bytes` | The source it describes; size is the staleness check. |
| `media_last_modified`, `media_etag` | Recorded where the store reports them; advisory only. |

Schema metadata records the format name, format version (1), and the run's artifact contract (see
"Reconciliation"). Readers accept every supported format version and reject others, extra rows,
mistyped columns, and nulls in required fields, without casting. Frame columns stay Arrow-native.

Placement ([`placement.py`](../../../cosmos_curator/next/recipes/mp4_index/placement.py)) splits each
source where `session_id_path_depth` puts its session:

```text
src: {src_root}/{session_id}/{source_dir_struct}/{name}.mp4
dst: {dst_root}/{session_id}/{optional_path}/{source_dir_struct}/{name}.mp4.index.arrow
```

`output.index_placement.mode` is `separate_root` (default; `dst_root` is `root`, or
`{output.path}/index`) or `beside_source` (`dst_root` is the source's own `src_root`, which needs
write access to the source tree). `optional_path` defaults to none. A separate root drops
`src_root`, so session IDs must be unique under it; within one manifest the
`SessionCameraIdCollisionError` check guarantees it, and across manifests the embedded
`media_location` refuses a collision. Path-prefix discovery never selects `*.index.arrow` files.
Source media remains in its original storage.

Failures append to `errors.lance` (`ERROR_SCHEMA`): `video_id`, `media_location`, `error_type`,
`error_message`, `attempted_at`.

## Frame indexing

PyAV is the reference indexer: the published frames and timestamps are libav's reading of the
video, with as little reinterpretation as possible.
[`box_probe.index_from_boxes`](../../../cosmos_curator/sensors/containers/mp4/box_probe.py) lays one
video's extracted boxes out as a file the size of its source: the source's `ftyp` at offset 0 and
`moov` right after it (`moov` at offset 0 for a source without `ftyp`), each `moof` at its source
offset (a `trun` data offset may be relative to it), a `free` or `mdat` header spanning each gap, and
zeros in place of media. The `ftyp` is read from the source's head, from the range the `moov` fetch
already holds; libav reads a file without one as QuickTime. libav takes each sample's decode time, composition offset, byte
range, and duration from the boxes, so a full demux of that file reports the source's packets
without reading the source. libav also derives a demuxed packet's key flag from its payload, so
zero-filled media demuxes with no keyframes. Keyframes therefore come from libav's header index,
built from `stss` or `trun` sample flags, which must agree with the demux on every sample's decode
time and byte range. The demux reads one zero byte per source byte from memory, about 0.16 s for a
102 MB fragmented camera recording.

The indexed stream is the one libav ranks best (`container.streams.best("video")`). Decode times
and composition offsets (`pts - dts`) are libav's, and the duration spans the decode times plus the
last packet's duration as libav reports it, for fragmented and nonfragmented tracks alike. libav
substitutes a 1/1 time base for an `mdhd` timescale of 0 or 2^31 and above without rescaling the
ticks, so such a video fails with `UnsupportedTimescaleError`. A gap of 1-7 bytes between boxes
cannot hold a filler header and fails with `BoxLayoutUnsupportedError`. PyAV warns when one of the
indexed trak's `stts`, `ctts`, `stss`, `stsc`, `stco`, `co64`, `stsz`, or `stz2` tables declares
entries past the end of its box, and still returns libav's index, which may hold values read from
the bytes that follow.

Metadata comes from the same stream: native MP4 `track_id`, codec name, full `extradata` (the `avcC`/`hvcC` record a
decoder needs), time base, dimensions, frame and keyframe counts, duration, frame rate, and bit
rate. `encoder_tag` is the stream's `encoder` tag, and `elst_bytes` is copied verbatim from the
indexed trak's `edts/elst`, matched by track ID. When libav reports no frame size, as for MPEG-4
Part 2, whose size it learns only from frame data that the zero-filled layout lacks, the width and
height come from that trak's first `stsd` sample entry; a sample entry too short to hold them fails
the video with `MalformedBoxHeaderError`. libav does not report the `avcC` fields,
`nal_length_size`, chroma format and bit depths, `btrt`, `mvhd`/`tkhd` creation and modification
times, `track_matrix`, or the `tkhd` display size, so these are null; decoders read the same
values from `extradata`. The required `track_id` identifies the selected MP4 track, independently
of its position among all streams or video streams and independently of the logical `camera_key`.
Index-backed decoding selects this exact track and fails if it is absent. One manifest row still
describes one automatically selected track per file; there is no track-selection configuration.

PyAV does not read UUID boxes. When the caller passes an extension, the box walker indexes the
video alone, running the extension's UUID handlers as it lists the samples, and every metadata
field comes from its own box parsing. Its frames are checked against the source size like PyAV's.
The contract ID records which indexer built a row, so one manifest table never mixes the two.

The two indexers are known to differ on:

- Negative composition offsets: libav raises every offset by one shift so none is negative, and
  lowers a nonfragmented track's decode times by the same amount; the walker keeps the stored values.
- Large version-0 composition offsets: libav ignores the `ctts` version and reads every offset as
  signed; the walker reads version 0 unsigned, as the format defines it. The indexers therefore
  disagree on any version-0 offset of 2^31 ticks or more: `0xffffffff` is 4,294,967,295
  media-timescale ticks to the walker and -1 tick to PyAV. A keyframe with such an offset can land
  after the frames it should precede in presentation order. The walker's index still builds, but a read
  starting at one of those frames fails with `no preceding keyframe can decode presentation position`
  unless an earlier keyframe in decode order can start the decode. libav also accepts `ctts`
  versions other than 0 and 1, which the walker refuses.
- Duration: where the container states no duration for the final sample, libav estimates one.
  The walker takes a nonfragmented track's from `mdhd` and adds a fragmented track's stored final
  duration to its decode-time span.
- Stream selection: libav ranks streams by its own heuristics, which can choose a different video
  track than the walker's, as in the MJPEG-then-H.264 test clip.
- Metadata: the fields above are null on PyAV rows and populated on walker rows.
- Layouts: the walker refuses some fragment layouts PyAV indexes, including composition offsets in
  fragments, several `traf` or `trun` boxes per `moof`, and samples in `moov` beside fragments.
- Codecs: the walker supports only H.264 and HEVC sample entries (`avc1`/`avc3`/`hev1`/`hvc1`).

For training data, encode without B-frames, frame reordering, or edit lists. Those are what make
decode order, presentation order, and stored timestamps diverge, and so where indexers, decoders,
and players disagree.

## Reconciliation, artifact reuse, and failure policy

Reconciliation keys on `video_id` alone, which is permanent once committed -- so a fix to how a video is
extracted needs a separate signal to find rows it predates.
[`ResolvedMp4IndexConfig.artifact_contract`](../../../cosmos_curator/next/recipes/mp4_index/config.py)
names exactly the settings that change an artifact's content for identical input bytes, including
the recipe and which indexer it uses, and is embedded in every artifact. Recipes that share an
indexer can join different frame columns, so `kind` keeps one from reusing another's artifact:

```python
{
    "kind": config.kind,
    "format_version": 1,
    "extraction_version": 4,  # bumped manually when extraction semantics change
    "indexer": indexer,  # "pyav", or "box_walker" when an extension runs
    "container_kind": config.input.container_kind,
}
```

`extraction_contract_id` hashes that plus `session_id_path_depth`, which changes the
manifest's identity columns but not artifacts, and is stamped on every manifest row as run
provenance. Interpretation-layer behavior (e.g. edit-list application) is deliberately excluded:
that code runs at read time against already-persisted undecoded fields, so a fix applies to every
existing artifact on its next read. Nanosecond timelines are likewise computed from stored ticks;
consumers that persist values derived from them version those values in their own contracts. Placement and execution-only tuning (`chunk_bytes`, actor pool
sizing) are excluded too -- neither changes the content.

Before reconciliation, [`lance_sink.validate_committed_versions`](../../../cosmos_curator/next/recipes/mp4_index/lance_sink.py)
scans the whole manifest table (not just this run's own candidates -- a row for a video outside this
run's set would otherwise go unchecked forever) and raises, naming how many rows are stale, if any row's
`record_schema_version`/`extraction_contract_id` doesn't match the current run's. Fixing stale rows --
recreating the table and rerunning, or a scoped backfill -- is a deliberate, separate action; a normal
run never attempts it automatically.

Before fetching a video's boxes, the run reads any artifact already at its placement. One with the
same artifact contract, `media_location`, and source size is reused without reading the source's
boxes. One whose size differs, or that cannot be read as an artifact, is re-extracted from the
source and overwritten (`write_media`: local temp file, fsync, rename; whole-object S3 PUT). One that
names another `media_location` or another contract is never overwritten: the run fails with
`IndexArtifactConflictError`, naming the path and both values, rather than recording a per-video
error that `skip_known_failures` would make sticky. Write to a new `root` or `optional_path` instead.
A missing artifact is created only if still absent (`write_if_absent`), so when two runs sharing a root
both find none, the second judges the first's artifact by the same rules instead of replacing it.
**Known gap**: equal-size in-place replacements are not detected.

After an `extraction_version` change, a run refuses an existing manifest and fails on any existing
artifact at its placement. Rerun into a new `output.path`, and give the artifacts a new placement
unless they follow it under the default `{output.path}/index`: with a `separate_root` `root` set,
choose a new `root` or `optional_path`; with `beside_source`, whose artifacts stay in the source
tree, set a new `optional_path`, even if none was set before. Version 3 refuses tables and sample entries whose declared contents
extend past their box; well-formed videos index identically under versions 2 and 3. In version 4,
the box walker accepts `ctts` versions 0 and 1, reading version-0 offsets as unsigned and
version-1 offsets as signed, and refuses every other version; PyAV rows index identically under
versions 3 and 4.

| Outcome | Where it lands |
| --- | --- |
| `UnindexableVideoError` (box-format refusal) | `errors.lance`, per-video |
| `BoxProbeReadError`, `BoxProbeMismatchError`, `BoxLayoutUnsupportedError`, `UnsupportedTimescaleError`, `InvalidFrameByteRangeError` (PyAV cannot index the boxes; `UnindexableVideoError`s) | `errors.lance`, per-video |
| `UnresolvableMediaLocationError` (path too shallow for session/camera derivation) | `errors.lance`, per-video |
| `FileNotFoundError` (an explicit `uris` entry that's missing -- no upfront `HEAD`) | `errors.lance`, per-video |
| Manifest table has rows from a different contract/schema version | Whole run refuses before dispatch |
| Separate index root refuses a probe write (`IndexRootNotWritableError`) | Whole run refuses before discovery |
| Existing artifact for another source or contract (`IndexArtifactConflictError`) | Whole run fails; no per-video error row |
| Artifact read or write denied, or other storage errors | Whole run fails; no per-video error row |
| Extension contract violations or unexpected extension errors | Whole run fails; no per-video error row |

Before the demux, every frame's byte range in libav's header index is checked against the source
file size, as is every range the box walker lists when an extension runs. Negative offsets or
sizes and ranges extending past EOF, as in a truncated source, produce an
`InvalidFrameByteRangeError` per-video failure without demuxing or decoding frames.

Extensions report malformed source data through explicit `UnindexableVideoError` subclasses.
Refusals from extension construction, handler registration, or parsing become per-video failures.
Unknown or duplicate columns, schema/type mismatches, and incorrectly shaped extension batches fail the run
without adding the video to `errors.lance`. Previously recorded failures can
be retried with `--set execution.skip_known_failures=false` after fixing the extension.

Every video's own extraction is a real network read against `media_location`, and a fragmented run's
moof walk reads the whole source sequentially -- the large-source-download pattern
[`ray-data.md`](ray-data.md)'s own `curator_io` section covers. `run_config` reserves one `curator_io`
slot per actor task unconditionally.

Indexing actors retain MP4 boxes and frame arrays, stream source reads when needed, and do not
keep whole videos or decoded frames in memory. Observed actor memory use is about 300–400 MB,
so this recipe can support a higher IO budget than stages that buffer full videos. For a new local
Ray node, the slot budget defaults to the process's available CPU count;
`COSMOS_CURATOR_RAY_IO_SLOTS_PER_NODE` overrides it. Existing clusters retain their launch-time
resource budgets. Indexing actors reserve 0.5 GiB by default, adjustable through
`execution.actor_memory_gb`.

## Running

```bash
cosmos-curator pipeline template mp4-index > mp4-index.yaml
cosmos-curator pipeline validate mp4-index.yaml
pixi run --as-is run-pipeline mp4-index.yaml
```

```yaml
schema_version: 1
kind: mp4-index
input:
  uris: [s3://example-bucket/raw/example.mp4]
  container_kind: nonfragmented
output:
  path: s3://example-bucket/mp4-index/
  index_placement:
    mode: separate_root  # or beside_source
    root: null  # separate_root only; null means {output.path}/index
    optional_path: null  # e.g. derived/mp4-index, below each session
```

`manifest.lance` and `errors.lance` are written under `output.path`; artifacts go where
`index_placement` puts them. Local/shared paths are supported in place of S3, visible to every Ray
worker. Older manifest layouts require a fresh output dataset.
