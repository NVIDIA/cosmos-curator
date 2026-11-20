# MCAP index

`mcap-index` builds measurement-time indexes using `cosmos_curator.sensors`. One MCAP file is one work item,
one Arrow artifact, and one canonical Lance outcome. It supports local files and S3 objects. Source files must
remain immutable across runs. Several configured channels can be indexed together; unmatched channels retain
their metadata and scan access. A file with no matching channels produces a terminal error.

Generate a config and run it with the standard pipeline entrypoint:

```bash
cosmos-curator pipeline template mcap-index > mcap-index.yaml
pixi run --as-is -e default run-pipeline mcap-index.yaml
```

S3 access uses the standard Curator profile file (`COSMOS_S3_PROFILE_PATH`) and `execution.storage_profile`.

The template selects canonical GPS, IMU, and egotrajectory protobuf schemas. Rules match `schema_name` and an
optional exact `topic`; channel IDs may differ between files. Overlapping rules fail the run. Each rule selects
a sensor-library `decoder`, a mapping dictionary, and explicit `time_axes`. Omitting `mapping` resolves the
existing canonical mapping for that decoder into the config. Clock labels describe the source; they do not
perform synchronization or establish comparability between recordings.

Configuration v2 uses the common `mp4-index` discovery and placement controls. `input` accepts either `uris` or
`path_prefix` plus required `globs`. Prefix discovery applies relative-path `globs` and `exclude_globs`, sorts matches,
then applies `input.limit`. Matching is case-sensitive `fnmatch` (`*` crosses directory boundaries); hidden working
directories are excluded. Explicit URI mode rejects globs, exclusions, and limits. Local paths resolve from the working
directory and must be accessible to workers.

`input.limit` caps discovered candidates, including files already indexed. The shared append `execution.max_items`
caps pending files in a new publication selection instead; unfinished selections resume unchanged before discovery.

## Output and recovery

`output.path` contains `manifest.lance` (one outcome per file) and `.recovery` (the shared append workspace).
The manifest records source URI/size/revision, artifact location, extraction identity, channel/timestamp summaries,
and terminal diagnostics. Terminal errors remain in this canonical manifest; there is no separate error journal.

`output.index_placement` matches `mp4-index`:

- `mode: separate_root` (default) mirrors sessions under `root`, defaulting to `{output.path}/index`.
- `mode: beside_source` places artifacts in each source session and requires write access there. `root` is forbidden.
- `optional_path` inserts a relative directory below the session in either mode.

For source `{source-root}/{session}/recorder-00/gps.mcap`, place the index with its session using:

```yaml
schema_version: 2
# Other input/channel/execution sections omitted here; generate a complete config with pipeline template.
output:
  path: s3://example-bucket/index/mcaps
  index_placement:
    mode: beside_source
    optional_path: index
execution:
  session_id_path_depth: 2
```

The artifact becomes `{source-root}/{session}/index/recorder-00/gps.mcap.index.arrow`. With a separate root, that
root replaces `{source-root}`. `execution.session_id_path_depth` counts directories above the filename, defaults
to two, and must be uniform across the input set. Two source roots mapping to the same destination are rejected.
The source bytes are never modified. Existing incompatible artifacts fail explicitly instead of being overwritten.

Source IDs hash normalized source URIs. Extraction contract IDs depend on mappings/clocks/index semantics, not
placement or tuning. Artifact contents are unchanged by placement. Saved-result compatibility includes resolved
placement and session depth, so changing those requires a fresh output catalog/recovery workspace. V1 config and
recovery state are superseded; existing v1 measurement artifacts remain readable by sensor-library consumers.

The recipe uses `AppendSpec` and `run_append`, with one file per checkpoint by default. Each artifact is fully
written before its result is checkpointed. Atomic create-if-absent publication tolerates task replay. A compatible
artifact from an interrupted attempt can be reused before staging source bytes; conflicting or invalid artifacts
fail explicitly. Source revisions are opaque backend ETags or local modification times, not content hashes.

Results remain staged until the selection is published in one atomic Lance append. Restart retains the saved
selection and filters completed file IDs before media access. Publication retries consume staged results.
Completed reruns select no work; they may rediscover inputs to find new files. One active writer owns an output
table and its recovery workspace. Keep that storage intact across driver or cluster replacement.

Malformed or unsupported input and deterministic source-read failures produce terminal diagnostic rows. Transport,
credential, artifact publication, and unclassified failures propagate, preserving recoverable work. Exceeding
`source_max_bytes` also propagates so the cap can be raised on resume. Published terminal errors require a new
output to retry. Changed mappings, clocks, or indexing semantics require a new result contract and output root.
Do not compact, rewrite, or delete canonical Lance rows while using shared append recovery.

## Tuning and limits

`execution.min_actors` and `max_actors` bound the pool; `num_cpus` and `actor_memory_gb` (GiB, nullable) reserve
resources per actor. `no_progress_timeout_s` sets the Ray Data stall timeout. Each actor reuses decoder configuration
and storage clients, stages one source at a time through `MediaObjectReader`, and scans the local binary file.
`media_attempts` controls transient download attempts. `rows_per_checkpoint`, `rows_per_fragment`, `commit_attempts`,
and `progress` use the shared append settings. These tuning knobs do not change result identity; `session_id_path_depth` affects destinations and recovery compatibility.

The index format supports stateless channels producing exactly one observation per message. Index building retains source
timestamp ordering, duplicates, and resets; rate and value-quality evaluation belong to data-integrity workflows.
The recipe currently uses full sensor decoders to extract timestamps. Stateful/aggregated payloads, native
proprietary Hyperion readers, and timestamp-only decoding remain separate work.

Restart recovery is tested on local Ray. Managed-worker churn and large-cluster performance remain unqualified.
See the [artifact contract](../../../../docs/curator/reference/sensor-library-mcap-index-artifact.md).
