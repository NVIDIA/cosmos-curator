# Multimodal split

Create episodes from indexed MP4 cameras and indexed MCAP channels using `cosmos_curator.sensors`.
Planning selects each session's common time coverage; splitters process groups of up to four adjacent episodes.
Each group shares coalesced camera reads and a decode pass. Decoding and encoding run on separate threads.
Failures restart the remaining decode pass while preserving successful sibling clips.

## Inputs and source intervals

Configuration version 2 requires an MP4 catalog, an MCAP catalog when MCAP sensors are configured, and an
explicit timestamp field and clock for each sensor. Use the
[multicamera example](../../../../examples/multimodal-multicamera-split.yaml) or generate a config:

```bash
cosmos-curator pipeline template multimodal-split > multimodal-split.yaml
pixi run --as-is -e default run-pipeline multimodal-split.yaml
```

Each clip contains exactly the source observations whose configured timestamps fall in
`[start_ns, exclusive_end_ns)`. Source order and duplicate timestamps are preserved. An observation exactly
at a shared boundary belongs to the later clip. Video decoding may read dependency packets outside the
interval, but those frames are excluded from the output.

All selected timestamp fields must declare the same clock, asserting the common timeline supplied by the
caller. Clock conversion belongs to callers. Session planning and contiguous streaming require nondecreasing
source timelines. Each MCAP index must declare the configured field and clock; `topic` or `channel_id` selects
a stream when a recording has several.

Cameras retain every selected frame and transcode at their indexed playback rate. Output DTS/PTS describe
the new playback timeline; original camera-event timestamps remain in the output index. MCAP messages are copied
with payloads, schemas, channel metadata, log/publish times, sequences, and measurement timelines preserved.
Output MCAP indexes slice the source timelines and extraction settings onto new message locations and channel
IDs without decoding payloads. An empty MCAP selection produces an empty indexed channel. A camera interval
without frames is an episode data failure; valid sibling episodes can complete.

Input recordings and indexes must remain unchanged, and catalog/artifact metadata must agree. Catalog lookup
checks source locations and sizes; splitters check planned timeline fingerprints. Same-size source replacement
is not detected. Alignment, interpolation, and IMU integration belong to consuming workflows.

## Output layout and indexes

Clips live under `sessions/<source_session_id>/<clip_id>/` within the output root. Media retain source-relative
paths and filenames. Session-local camera and MCAP index paths are preserved; external input indexes become
`index/<source-relative-media-path>.index.arrow`.

Channels selected from one source MCAP share one output file. Canonical descriptors retain each channel's
remapped ID. Sensor clip counts describe logical channel windows; byte totals count each physical file once.

A camera's standalone Arrow index contains the standard MP4 decoder/seek metadata plus source frame IDs,
original camera-event times, selected time axis, encoded-media checksum, and split-contract digest. The standard
sensor-library index reader accepts these extra columns. Canonical media descriptors reference standalone indexes
through `index_uri` and full-file SHA-256; no per-camera Lance table is needed. Episode rows have no shared
frame-rate or row-count fields; each camera index records its own frame count.

`output_index.open_episode_camera()` yields source timestamps and RGB frames while its context remains open.
MCAP descriptors reference [measurement indexes](../../../../docs/curator/reference/sensor-library-mcap-index-artifact.md)
ready for source-time selection.

## Publication and recovery

Media is published before its self-contained index. A matching camera index permits media reuse after checksum
and split-contract validation. Conflicting existing bytes fail rather than being replaced. Acknowledged writes
need no readback. An interruption before index publication can leave media that a later attempt finishes publishing.
Known source defects become terminal error outcomes; infrastructure and unclassified failures remain retryable.

The canonical `session_results.lance` row contains every planned episode or error outcome for one source
session. Standard append passes populate `episodes.lance` and `errors.lance`; all three passes must finish
for the run to succeed. Replays use the same publication contract and source immutability assumptions.

## Compatibility

Media contract version 10 uses strict intervals. Earlier clips could include neighboring observations and
cannot be reused as equivalent results. Use a fresh output directory; existing source MP4 and MCAP indexes
remain compatible and need no rebuild.

Split contract digest version 12 reads `pts_ns` and `edited_pts_ns` camera timelines as single conversions of
combined MP4 ticks. On time bases without whole-nanosecond ticks, such as 1/90000 s, earlier runs could place
a frame a nanosecond off, changing episode bounds and identities, boundary frames, and recorded source times.
A run refuses any output written under version 11; use a fresh output directory. Outputs timed on EOF, SOF, or
MOE keep their recorder-clock values, but presentation order can change for frames whose PTS tied under either
rounding. Source MP4 indexes need no rebuild.

Captioning and CoC consume these indexed source-window episodes. See their
[timestamp tolerance settings](../../../../docs/curator/design/multimodal-av-captioning.md#timestamp-tolerances)
and [CoC configuration](../../../../docs/curator/design/multimodal-av-alpamayo-coc-labeling.md#configure-and-run-the-recipe).
Embedding still requires earlier aligned episodes.

Source selection, grouped reads, publication failures, and fresh-driver/cluster recovery are covered by the
[recipe tests](../../../../tests/cosmos_curator/next/recipes/multimodal_split/). Managed-worker churn and
large-cluster behavior remain unqualified.
