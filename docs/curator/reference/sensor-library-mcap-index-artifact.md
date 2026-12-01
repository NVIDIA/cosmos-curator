# MCAP Measurement Index Artifact

An artifact indexes one unchanged MCAP source. It stores channel/schema metadata, physical message locations,
and declared timestamp timelines. Loading permits bounds and measurement selection without reading source
payloads; reading selected messages still requires the MCAP and a compatible decoder.

## Format and versioning

Version 1 is an uncompressed, single-row Arrow IPC file. The exact layout and nullability are defined by
`INDEX_ARTIFACT_SCHEMA` in [index_artifact.py](../../../cosmos_curator/sensors/containers/mcap/index_artifact.py).
Its UTF-8 schema metadata contains:

| Key | Value |
| --- | --- |
| `mcap_index.format` | `cosmos-curator.mcap-index` |
| `mcap_index.format_version` | `1` |
| `mcap_index.content_contract` | Canonical JSON extraction configuration |

Changing the layout or stored field meanings requires a format-version change. Channel selections, timestamp
axes, and extractor settings change the content contract. `<source>.mcap.index.arrow` is a caller naming
convention; the library accepts binary streams and leaves naming and publication to callers.

The root records source identity, size, optional revision, schemas, channels, chunks, and indexed streams.
Each indexed stream stores its complete message count, message locations, and one timestamp array per axis.
An empty indexed channel is distinct from an unindexed channel. Source schema/channel definitions are retained,
including metadata for unindexed channels. Topic names can be shared; native channel IDs identify streams.

## Observation identity and time

An observation is identified by `(channel_id, message_ordinal)` within its source. The ordinal is its zero-based
position in channel recording order. Neither timestamps nor the MCAP sequence counter define identity.
V1 requires stateless decoding with exactly one observation per message. Every message in a selected channel
is indexed; missing required timestamps or extraction failures fail the build instead of truncating it.

Each axis has a nonempty timestamp-field name, a declared clock, and one signed int64 nanosecond value per
message. Requested axes must be complete. Duplicate timestamps, backward jumps, and resets remain in recording
order. Lookup may use a sorted search structure while retaining original ordinals and timestamp arrays.

The selected field and clock have the
[sensor API's meaning](../guides/composable-sensors.md#time-and-interval-selection).
Measurement time, packet receipt time, and media presentation time describe different events even when they
share a clock. Matching clock names do not establish synchronization. Readers do not substitute MCAP log time
for a missing measurement timestamp or infer clock conversions.

## Physical locations

Chunks are ordered by source-file offset; their row position is `chunk_id`. Messages use one representation:

| Storage | Required location fields | Null fields |
| --- | --- | --- |
| Outside a chunk | Absolute `file_offset` | `chunk_id`, `message_offset_in_chunk` |
| Inside a chunk | `chunk_id`, `message_offset_in_chunk` | `file_offset` |

Chunk-relative offsets address the uncompressed records buffer. Record lengths include the MCAP record envelope;
message lengths also include the Message header. Locations retain source order and cannot overlap or exceed
source/chunk bounds. Channel and chunk ID zero are valid; schema ID zero means the channel has no schema.

## Content contract and source compatibility

Reuse requires matching source identity, byte size, revision, and expected content contract. Revision tokens
are caller-supplied and opaque. An absent revision asserts source immutability; equal sizes cannot detect
same-length edits. Loading does not contact source storage; callers check compatibility before use.

The content contract records every extraction choice:

| Field | Meaning |
| --- | --- |
| `indexing_version` | Positive version identifying builder semantics |
| `streams` | Selected channels, sorted by native channel ID |
| `streams[].channel_id` | Native channel ID |
| `streams[].extractor_id`, `streams[].extractor_version` | Stable extractor identity and version |
| `streams[].configuration` | Resolved settings, including mapping contents and explicit conversions |
| `streams[].time_axes` | Field-sorted `{field, clock}` declarations matching the stored axes |

Mapping contents are recorded rather than their YAML filename. Execution resources, buffering, sampling grids,
and destination paths are excluded. Canonical JSON uses sorted keys, compact separators, ASCII escaping, and
finite numbers. Compatibility compares canonical bytes, preserving distinctions such as `true` versus `1`.
Schema descriptors and configuration remain data; loading never imports an extractor or executes YAML constructors.

## Reading, writing, and validation

Use `read_index_artifact` and `write_index_artifact` for binary I/O. `McapIndexArtifact.from_index` packages an
in-memory index with a source identity/revision; supply its resolved content contract when building the index.
`mcap_index()` exposes Arrow-backed message locations and timestamp arrays. `validate_compatibility()` checks
the expected source and extraction settings. See the [sensor guide](../guides/composable-sensors.md)
for composing indexed reads and writing source windows.

Readers and writers borrow streams and leave them open. Loaded indexes retain their Arrow buffers after the
artifact input closes. Writers finalize Arrow IPC before returning; callers own durable publication and cleanup.

- Artifact loading validates format, schema, nullability, identities, references, counts, ranges, axes, and content
  contract consistency without reading source payloads. Invalid artifacts raise `InvalidIndexArtifactError`.
- Reuse checks expected source identity, size/revision, and content contract. Incompatibility is explicit.
- Selected reads check source size and addressed records/chunks, including channel, length, decompression, CRCs,
  and decoded timestamps against the index.

Artifact validation does not prove every source payload is readable or meets rate/value-quality policies.
Data-integrity checks remain separate. Discovery, checkpointing, and catalog publication belong to the
[`mcap-index` recipe](../../../cosmos_curator/next/recipes/mcap_index/README.md).

### Collecting an index while writing an MCAP

[`RecordingIndex`](../../../cosmos_curator/sensors/containers/mcap/recording_index.py) collects timelines while
a caller writes a chunked MCAP with native message indexes. Register every channel and its complete timeline
declarations, then call `append` once per written message with its payload length and timestamp values. After
the MCAP writer finishes, `finish` pairs those values with physical locations from the native indexes. It reads
the summary and message indexes without decompressing media chunks. Wrapping the output with `sink` before
starting the writer also collects native message-index records as they are written, avoiding their reread.

Message metadata is spooled to private temporary files; media payloads are not retained. Serialize the resulting
`McapIndexArtifact` before closing the collector because its arrays borrow those files. Arrow artifact assembly
can still allocate memory proportional to the number of indexed messages. The MCAP and Arrow sinks remain
caller-owned; Arrow serialization also accepts write/tell-only sinks and completes partial writes.
