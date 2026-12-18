# Changelog

## Latest

## [2.12.0]

### Released

- 2026-12-18

### Breaking Changes

- Rename the `style-transfer` Pixi environment to `vllm-omni`. That environment
  has always carried the isolated vLLM-Omni dependency stack; it was originally named
  after Style Transfer because that was its only consumer, and is now used by other
  vLLM-Omni work too, so the function-based name no longer fits. Update the env name
  everywhere it is supplied: `pixi run -e style-transfer ...` and `pixi install -e
  style-transfer` invocations; `cosmos-curator slurm ... --pixi-envs style-transfer`;
  the managed Ray `runtime.pixi_envs` config field; the `cosmos-curator image build
  --envs ...` default list; the `GPU_TEST_ENVS` CI variable; `@pytest.mark.env(
  "style-transfer")` markers; and any `-e style-transfer` personal scripts. A live
  checkout using the new name needs a rebuilt image (the old name is gone, so `pixi
  install` for it will fail). A host Pixi environment named `vllm-omni` is an
  alternative only when mounted with `--pixi-path`; with `--curator-path` alone the
  image's baked environments are used, so the image must still be rebuilt. The
  `--style-transfer` CLI flag and `style_transfer` pipeline stage are unchanged.
- Move `data-integrity` and `di` to config `schema_version: 2`, with explicit `sources`,
  `sensors`, and `metrics` declarations. Regenerate configs and remeasure into a fresh store
  root; the store advances to schema version 7.
- Update `video-cut` span and `video-transcode` result contracts, including terminal transcode
  error fields. Re-create older outputs in a new location before continuing the video workflow.
  See the [cut](docs/curator/design/curator-next-video-cut.md) and
  [transcode](docs/curator/design/curator-next-video-transcode.md) compatibility notes.
- Move `multimodal-caption` to shared enrichment recovery. Each nonempty selection publishes in one result commit;
  no-op reruns make no result commit. Set `execution.max_fragments` to publish sooner and rerun while
  `remaining_fragments` is nonzero.
  Replace `execution.parquet_rows_per_file` (default 4096) with `execution.rows_per_checkpoint` (default 1000).
  JSON and CLI summaries use the shared enrichment fields; legacy per-fragment counters and model/prompt keys
  are removed. Stop the old writer before upgrading: compatible published captions are reused, while unfinished
  legacy work restarts. The current caption result-field contract is targeted for retirement in the first release
  after January 31, 2027; further enrichment will then require fresh caption pairs. Existing columns will remain
  readable. See the [cutover contract](docs/curator/design/multimodal-av-captioning.md#result-contract).
- Remove composable GPS, IMU, and ego-trajectory protobuf `host_timestamp_ns` mappings and time
  axes. Use MCAP recording timestamps for arrival timing; see the
  [sensor migration notes](docs/curator/guides/composable-sensors.md).
- Remove Slurm's job-wide `--gpus` option. Use `--gpus-per-node` or `--gres` instead.
- Remove `make_index_and_metadata`, `video_probe`, `VideoIndex`, `VideoMetadata`, and
  `VideoIndexCreationMethod.AUTO` from the composable sensor library, plus the
  `data-integrity` `check_video_index` diagnostic. Migrate custom callers to indexed sensor
  APIs or the shared video packet index.

### Added

- Add `video-task-annotate` for structured clip annotations and selection verdicts.
- Add `caption-judge` to compare captions from one or two clip tables through an
  OpenAI-compatible multimodal endpoint, publishing resumable pairwise judgments to Lance.
- Add `FfmpegMp4Decoder`, an FFmpeg reference backend for MP4 indexing and on-demand RGB
  decoding through `Sensor`, with conformance checks against the packet-based camera path.
- Add `multimodal-multiview-caption` for joint captions across synchronized cameras, and
  `multimodal-alpamayo-coc` for driving-event labeling with video and ego-motion context.
- Add an OpenAI-compatible endpoint backend to `video-caption`.
- Add source metadata gates and frame filters to `video-cut`, plus `clip-scores` for scoring
  encoded clips. Shared plugins cover blockiness, motion, aesthetics, and object presence.
- Extend composable sensors with Hesai P128 and NovAtel decoding, LiDAR motion compensation,
  measured clock mappings, PPS data, selected-stream MCAP reads, streaming MCAP writing, and
  Curator/Foxglove protobuf encoders.
- Add GPS invalid-position and maximum-speed metrics to data-integrity checks.

### Fixed

- Harden MP4 indexing and keyframe seeking, correcting composition timestamps, sample durations,
  box bounds, and selected-packet coverage. Restore MCAP reads without a `DataEnd` record.
- Start multi-GPU vLLM replicas correctly and keep Triton compile caches local to each node.
- Resolve Lance S3 regions from the bucket and preserve sensitive-file permissions during copies.
- Improve managed Slurm Ray teardown, node exclusions, mount checks, and persistent head logs.
- Measure only playback-presented frames in data-integrity checks using `edited_pts_ns`,
  excluding samples trimmed by MP4 edit lists. Rerun affected measurements to refresh results.

### Changed

- Make transcoded clips frame-exact, with optional integer frame rates and source-relative bitrates.
- Share MP4 packet indexing across video cutting, clip scoring, and transcoding, reading
  container boxes without scanning media payloads while preserving playback timing.
- Support in-memory media handoff and append-mode passthrough across video stages, fan-out
  checkpointing, and coordinated model-pool autoscaling with shared GPU budgets.
- Upgrade Ray to 2.61.0, Lance to 15.x, vLLM to 0.35.0,
  vLLM-Omni to 0.35.0rc1, CUDA to 13.2.1, and Pixi to 0.87.0. Raise PyAV and FFmpeg baselines
  and refresh image security dependencies.
- Provision shared Ray authentication tokens in Slurm submission and managed Ray runs. The
  fallback launcher disables authentication for unconfigured multi-node runs; configure a shared
  token to enable authentication there.

### Documentation

- Document the new recipes, filtering and scoring, sensor clocks and decoding, and
  Ray Data performance tuning.

## [2.11.0]

### Released

- 2026-12-01

### Breaking Changes

- Upgrade `multimodal-split` to config `schema_version: 2`, episode `record_schema_version: 6`,
  and `media_contract_version: 10`, switching from resampled clip grids to source-preserving
  half-open `[start_ns, exclusive_end_ns)` windows backed by `cosmos_curator.sensors`.
  - Require `input.mcap_index_uri` (from `mcap-index`) whenever MCAP sensors are configured,
    alongside a schema-version-10 `input.mp4_index_uri`. Require an explicit `time_axis` (`field`
    and `clock`) on every sensor, with all sensors declaring one shared clock.
  - Remove `clip.sampling_fps`, `video.max_delta_s`, and per-sensor `camera_alignment_fields`,
    `sampling`, `max_delta_ms`, and `max_gap_ms`. Replace `execution.split_session` with
    `execution.create_episode` (`num_cpus`, `memory_gb`).
  - Replace per-camera `.mp4.moov` and `.mp4.index.lance` outputs with standalone Arrow IPC index
    artifacts (`.mp4.index.arrow` and `.mcap.index.arrow`). Media descriptors rename
    `mp4_index_uri` to `index_uri` and add `source_index_uri` and `timestamp_field` (plus
    `source_channel_id`, `channel_id`, `index_uri`, and `index_sha256` on `sensor_media`), while
    episodes replace `sampling_fps` and `row_count` with `timestamp_clock`. Channels from one
    source MCAP share one output file, media retain source-relative paths under
    `sessions/<source_session_id>/<clip_id>/`, and the output root adds canonical
    `session_results.lance` and `errors.lance` alongside `episodes.lance` (replacing per-episode
    `create_episode.*.json` failure files).
  - Use a fresh output directory; existing episode datasets have no in-place migration.
    `multimodal-caption` and `multimodal-embedding` still consume aligned episodes
    (`record_schema_version: 3`, `media_contract_version: 6`) and reject both `v2.10.0`
    (`media_contract_version: 4`) and new source-window episode tables until those recipes adopt
    indexed-time selection.
- Upgrade `mp4-index` manifests to record schema version 10, moving per-video `metadata`,
  `frames`, `moov`, and `moof` payloads out of `manifest.lance` and raw `moov/`/`moof/` sidecars
  into one Arrow IPC index artifact (`<name>.mp4.index.arrow`) per video referenced by
  `index_location`. Remove `execution.skip_existing_sidecars`, `Mp4IndexOutputConfig`'s
  `moov_sidecar_root`/`moof_table_root`, `cosmos_curator.core.sensors.mp4.moof_schema`, and the
  deprecated sidecar helpers (`write_arrow_sidecar`, `read_arrow_sidecar`, `write_bytes_sidecar`,
  `read_bytes_sidecar`, `read_video_record`) from `cosmos_curator.next.recipes.mp4_index.contracts`.
  Rebuild older manifests into a fresh output dataset; matching artifacts are reused automatically,
  while existing artifacts for another source or contract fail the run with
  `IndexArtifactConflictError`.
- Advance shared append recovery workspaces to format version 6 to store selected work items in an
  immutable Arrow IPC `selection.arrow` snapshot instead of JSON inside `workspace.json`, enabling
  typed nested work-item schemas (`robot-action-split` replaces `spans_json` with typed `spans`).
  Published Lance tables remain compatible, but unfinished `v2.10.0` append recovery workspaces
  (such as `video-cut` and `robot-action-split`) are isolated and not resumed; clear unfinished
  staging and rerun pending work.
- Derive Curator Next pipeline kinds from recipe config models. `PipelineKind` is now a protocol
  rather than a dataclass of callbacks, and each recipe exports its kind as `PIPELINE_KIND` instead
  of a name such as `VIDEO_CUT_KIND`. `PipelinePreset`, `make_mp4_pipeline_kind`, and each recipe's
  config helpers, such as `resolve_config`, `resolved_config_to_json`, `config_schema_json`, and
  `config_template_yaml`, are removed. Existing config files still work. To migrate a recipe that
  lives outside this repository, follow
  [Configuration and CLI](cosmos_curator/next/AGENTS.md#configuration-and-cli); video-cut's
  [`pipeline_kind.py`](cosmos_curator/next/recipes/video_cut/pipeline_kind.py) is the short example.
  - Subclass `RecipeConfig` for the top-level config and `ConfigSection` for nested sections.
    `schema_version` and `kind` are single-value `Literal` fields with no default.
  - Replace `resolve_config(path, overrides=...)` with `Model.resolve(path, overrides=...)`, and
    `resolve_config_data(mapping)` with `Model.resolve_data(mapping)`.
  - Build `PIPELINE_KIND` with `ConfigPipelineKind` from the model, a `ConfigTemplate` whose
    example is the smallest runnable config, and a `run` function that imports the pipeline lazily.
  - Register the kind in `BUILTIN_PIPELINE_KINDS` as a `"module:PIPELINE_KIND"` string.
    `PipelineKindRegistry` now takes these references and imports a module only when its kind is
    selected.
  - For an MP4 indexing variant, subclass `Mp4IndexRunConfig` with its own `kind` literal.
- Remove `cosmos-curator pipeline presets list` and `presets show`. No Curator Next recipe defined
  presets. Legacy `video_split` configs still accept preset references, and `render` shows the
  expanded values.
- Remove `ACTOR_RESTART_BOUNDS` from `cosmos_curator.next.core.ray_runtime`. Curator Next actor pools
  now keep Ray Data's unlimited restarts and task retries. To migrate, delete the import and the
  `**ACTOR_RESTART_BOUNDS` argument, and leave `max_restarts` and `max_task_retries` unset.

### Added

- Add the composable `cosmos_curator.sensors` library alongside `cosmos_curator.core.sensors`,
  separating container access (`Mp4Container`, `McapContainer`), stream-bound packet producers,
  decoders (`CpuVideoDecoder`, `ProtobufDecoder` for GPS, IMU, and egotrajectory), explicit
  `TimeAxis(field, clock)` interval reads (`Sensor.read`), shared-grid multi-sensor sampling
  (`SensorGroup`, `AlignedFrame`), and container/index writers (`write_mp4`, `write_mcap_window`,
  `slice_mcap_index`) over caller-owned binary streams (`BinaryIO`). Canonical MP4 parsing,
  protobuf mapping, and data-integrity kernel implementations now live under
  `cosmos_curator.sensors` while legacy readers remain available during migration.
- Add the `mcap-index` Curator Next recipe (`kind: mcap-index`, `schema_version: 2`) to build
  per-file Arrow IPC measurement-time indexes (`.mcap.index.arrow`) and canonical `manifest.lance`
  catalogs for local and S3 MCAP recordings using shared append recovery and
  `output.index_placement` (`separate_root` or `beside_source`).
- Add `RecordingIndex` (`cosmos_curator.sensors.containers.mcap.recording_index`) to collect
  channel timelines while writing chunked MCAP files and assemble `McapIndexArtifact` without
  decompressing media chunks; `write_index_artifact` also accepts write/tell-only sinks and handles
  partial writes.
- Add static sensor extrinsics support from NCore V4 ITAR archives in
  `cosmos_curator.sensors.calibration` (`read_itar_extrinsics`, `rebase_trajectory`, `rotate_imu`),
  attachable through `Sensor(extrinsics=...)` and preserved across camera, GPS, IMU, and ego
  trajectory reads and sampling. Add `nvidia-ncore==19.9.0` to the `sensors` Pixi feature and the
  optional `sensors` package extra.
- Add `output.index_placement` (`mode: separate_root` or `beside_source`, optional `root`, and
  `optional_path`) to `mp4-index` to place per-video index artifacts under a custom root or beside
  each source session.
- Add independent episode splitting and cross-run session/episode checkpoint recovery to
  `multimodal-split`. Groups of up to four adjacent episodes share coalesced range reads and a
  decode pass with separate decode/encode threads and per-episode failure isolation; `run_append`
  commits `session_results.lance` and derives `episodes.lance` and `errors.lance` so interrupted
  runs resume without repeating completed sessions (controlled by `execution.max_items`,
  `execution.rows_per_checkpoint`, and `execution.commit_attempts`). Also add `channel_id`
  selection for MCAP sensors.
- Add the `video-dedup` Curator Next recipe (`kind: video-dedup`) to mark near-duplicate clips
  with SemDeDup over `video-embed` vectors (`224p`, `336p`, `448p`) partitioned by spherical
  e-means (`faiss-cpu==1.16.0` in `default` and `dev`), running on GPU (`execution.device: cuda`)
  or CPU and atomically enriching the clip Lance table with `dedup_cosmos_embed1_<variant>_v1`.
- Add the `video-decide` Curator Next recipe (`kind: video-decide`) and shared vLLM decision
  transform (`cosmos_curator.next.inference.decisions`) to answer System One typed questions
  (`noul`, `choice`, `score`) with probabilities over `video-caption` text and atomically enrich
  clip rows with `decision_<name>` and `decision_<name>_metadata`. Register `d3` (`vllm-sr/d3`) in
  `all_models.json` for `model-download`.
- Add local video input support to `video-cut`: `input.uris` accepts local file paths and
  `file://` URIs alongside S3 URIs, and `input.root_uri` recursively discovers local directories.
  Fixed-stride probes local files in place; TransNetV2 reads them through download actors.
- Add optional GPS stream checking (`gps.globs`, `gps.topic`, `gps.expected_hz`) to
  `data-integrity` and the standalone `di` CLI, measuring `foxglove.LocationFix` payload timestamps
  (`timestamp_source: sensor`) with the four timing metrics (ordering, rate, gap, jitter),
  rejecting resampled clips tagged with `cosmos_curator.sampling`, and adding `mcap` and `protobuf`
  to the `di` Pixi environment.
- Add `GpsData.log_times_ns` to carry each GPS message's MCAP `log_time` through `GpsSensor` reads
  and nearest alignment, and extend the YAML protobuf mapper with string equality and repeated
  key/value selectors (`metadata["key"]`), plus a `LocationFix` metadata validity example mapping.
- Add `phase_seconds`, `processed_rows`/`processed_items`, enrichment `errors` counts, and
  per-operator Ray Data `processing_stats` (`execution_stats`) to Curator Next run summaries across
  shared append, shared enrichment, and `video-dedup` runs.
- Add `--strip-ray-java/--no-strip-ray-java` to `cosmos-curator image build` to remove Ray's
  bundled Java runtime JARs during full image builds.

### Fixed

- Validate MP4 `stts`/`stsz` box bounds and constant-size `stsz` or default-size `trun` sample
  claims against actual source `file_size` before expanding sample arrays, raising
  `InvalidFrameByteRangeError` or `MalformedBoxHeaderError` instead of over-allocating on
  truncated or corrupt inputs.
- Preserve duplicate and non-monotonic timestamps in `cosmos_curator.sensors` `ImuData` and
  `EgoTrajectory` reads (matching `GpsData`) so data-integrity checks can report duplicates and
  resets, while consumers requiring ordered timelines (`multimodal-caption` ego context, nearest
  selection, and interpolation) enforce monotonicity explicitly.
- Preserve source MCAP channel metadata and propagate MCAP cut failure causes in
  `multimodal-split`.
- Preserve URI authorities (`s3://bucket`, `file:///`) and root paths (`/`) when joining or
  normalizing Curator Next locations through shared `join_location` in
  `cosmos_curator.next.utils.uris`.
- Allow `--set` dotted overrides to populate `null` config sections (such as optional sections
  written by `pipeline render`) and include `failed_session_metrics` in the `data-integrity` CLI
  summary message.
- Validate staged `paddle_ocr_det` and `paddle_ocr_rec` weights in `PaddleOCRModel.setup()` and
  disable `paddleocr` 2.x's automatic weight downloader so it cannot overwrite pinned Hugging Face
  `inference.json` weights with a legacy tarball; remove the unused angle-classifier warning.
- Keep `OTEL_EXPORTER_OTLP_CERTIFICATE` active in OTLP/HTTP trace and metric exporters when
  `REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE` is also set (via `OtlpHttpSession`), restoring private
  collector CA verification under OpenTelemetry 1.45+. Stop remote OTLP span export for the rest
  of a process after the first failed export (whether returning `FAILURE` or raising a connection
  error), avoiding per-span retry stalls while keeping local `.jsonl` span files intact.

### Changed

- `pipeline template` prints a small editable example for each Curator Next recipe. Use
  `pipeline schema` to discover settings and `pipeline render` to save a config with all
  resolved values pinned. The YAML and `template --json` use the same public field names.
- `template --json` derives required inputs from the model and includes recipe-specific hints for
  alternatives and runtime inputs. For `video-caption`, the required `model` section accepts
  `{}` to use the default variant.
- The `mp4-index` example uses a session and camera layout the default indexer can identify.
  The `data-integrity` example allows container presentation timestamps for cameras without
  an MP4 index. Omitting the clock setting from a config still selects recorded EOF timestamps.
- Curator Next actor pools wait out worker loss. The vLLM stages, robot-action-caption's media
  actors, multimodal-embedding, the embeddings fill workers, and video-cut's TransNetV2 inference
  used to fail a run after a few restarts or task retries. The cost: an item that kills its actor
  every time, such as a request that crashes the vLLM engine or a clip that runs a decoder out of
  memory, now retries until nothing else moves and Ray Data's no-progress guard fails the run,
  30 minutes later by default.
- `inference_concurrency: auto` allows at most one model actor or vLLM replica per inference batch
  of the selected rows in video-embed, video-caption, multimodal-caption, and multimodal-embedding,
  as robot-action-caption already did. A small fresh run no longer loads models that get no work;
  on a resume the count still includes rows an earlier attempt finished.
- The vLLM recipes keep loaded replicas while their pool has work in flight, as video-embed already
  did, instead of dropping replicas above the starting count whenever utilization dips. The setting
  covers every actor pool in those plans, including vLLM's CPU stages and robot-action-caption's media
  actors, and video-embed now scales up at a utilization of 1.0 rather than Ray's 1.75. Video-embed
  gains `execution.inference_gpus` to place several inference actors on one GPU.
- Speed up `video-cut` TransNetV2 scene cutting: default `execution.transnetv2.cpus` to `1`
  (scaling up to 8 decoder threads with a helper resize thread for long sources) and
  `window_batch_size` to `16`, start largest listed sources first, cap concurrent read tasks at
  64, allow two overlapping sources per inference actor, set `op_resource_reservation_ratio` to
  `0` on the plan context, and speed up local directory scanning. Under TF32, batching 16 windows
  can slightly shift scores near `split.threshold` and alter a small fraction of boundary cuts.
- Consolidate Curator Next media reads, error classification, and temporary file staging into
  `MediaObjectReader` (`cosmos_curator.next.utils.media_reader`), replacing
  `cosmos_curator.next.utils.source_objects` and recipe-local downloaders. Add
  `execution.media_attempts` and `execution.source_max_bytes` (default 8 GiB) to `video-cut`, and
  require positive recorded source sizes in `video-transcode`.
- Share bounded `curator_io` whole-object source downloads through `MediaFetch`
  (`cosmos_curator.next.media.fetch`) in `video-transcode` and `video-cut` (TransNetV2), adding
  `execution.media_concurrency` (default `auto`) to both recipes.
- Share Ray Data vLLM inference setup through `VllmProcessorConfig`, `VllmStageMemory`, and
  `build_vllm_transform` in `cosmos_curator.next.inference.vllm`, adopted by `video-caption` and
  `robot-action-caption` (replacing `robot_action_caption.engine`).
- Restrict `cosmos_curator.core.sensors` `GpsData` construction checks to structural invariants
  (dtypes, shapes, row counts, validity pairing, and bracket consistency) so defective batches pass
  through to data-integrity checks while alignment validates its own preconditions; add
  `GpsSensor.iter_recorded()` for written-order reads.
- Upgrade runtime Docker base images from CUDA 13.0.3 on Ubuntu 24.04 to CUDA 13.5.0 on Ubuntu
  26.04 (with `nsight-systems-2026.5.2` when Nsight is enabled and a single-line OCI description
  label for enroot < 4.1.2 compatibility).
- Upgrade Ray to 2.60.1, Lance (`pylance`) to 15.0.0 (including container field IDs in enrichment
  and caption fragment publication tracking), and Pixi in runtime images to 0.85.0 (updating
  `pixi.toml` platform entries to `subdir`).
- Upgrade both regular vLLM inference and style-transfer vLLM-Omni to vLLM 0.34.0 and vLLM-Omni
  0.34.0 on PyTorch 2.14.0, torchvision 0.29.0, `huggingface_hub >= 2.0.0`, and
  `transformers < 5.23.0` (under vLLM 0.34's extensible KV cache default, an unset
  `gpu_memory_utilization` resolves to 1.0).
- Update security baselines: raise Pillow to `>=13.0.0` across remaining environments (`core`,
  `cuml`, `media`), `soupsieve` to `>=4.0.0`, `filelock` to `>=4.2.1`, and `dnspython` to
  `>=2.9.2`.

### Documentation

- Add the Composable Sensors guide (`docs/curator/guides/composable-sensors.md`), the MCAP
  Measurement Index Artifact reference
  (`docs/curator/reference/sensor-library-mcap-index-artifact.md`), recipe READMEs for
  `mcap-index`, `multimodal-split`, and `video-decide`, and runnable sensor examples under
  `examples/sensors/`.
- Document `video-dedup`, shared vLLM and decision transforms, `MediaFetch`, Ray Data execution
  statistics and tuning workflows, `mp4-index` Arrow artifacts, GPS data-integrity checks,
  `LocationFix` metadata validity mappings, and NCore ITAR static extrinsics.
- Add the Alpamayo CoC API integration contract
  (`docs/curator/design/alpamayo-coc-integration-api.md`) and Alpamayo CoC labeling recipe design
  (`docs/curator/design/multimodal-av-alpamayo-coc-labeling.md`).

## [2.10.0]

### Released

- 2026-11-10

### Breaking Changes

- Upgrade `mp4-index` manifests to record schema version 9, adding the selected MP4 `track_id`
  and source `ftyp_bytes` to metadata. Rebuild older manifests into a fresh output dataset;
  existing `moov`/`moof` caches remain reusable, but rebuilding reads each source's `ftyp` again.
- Require `input.mp4_index_uri` in `multimodal-split`, with a current, usable index record for
  every camera. Remove legacy timestamp NPY inputs and direct source-container indexing from
  the splitter. Build a manifest with `mp4-index` first; recorded EOF/SOF/MOE clocks require
  a recorder-specific index extension, while ordinary indexes provide container timing.
- Replace `multimodal-split` output timestamp NPY sidecars with per-camera `.mp4.index.lance`
  manifests and `.mp4.moov` decoder headers. Episode record schema 3 and media contract 4 replace
  the camera descriptor's timeline and sensor-timestamp locations and hashes with `mp4_index_uri`
  and `index_sha256`. Use a fresh output root; existing episode datasets have no in-place migration.
  Read output frames and both clocks through `open_episode_camera(episode_row, camera_key)`.
- Replace `multimodal-split`'s per-camera `allow_pts_fallback` with ordered
  `camera_alignment_fields`, defaulting to `[eof_ns]`. Select the first complete indexed clock
  for each camera; use `[eof_ns, edited_pts_ns]` to explicitly allow container presentation times
  when recorded EOF is unavailable. Changing clock preferences changes the split contract.
- Replace `StreamingCameraSensor`'s `timestamps_ns` constructor argument with an indexed
  `alignment_field` and optional paired `metadata`/`frame_index`. The default alignment is
  `VideoFrameAlignmentField.PTS_NS`. `Mp4FrameIndex.pts_ns` now means presentation time before
  playback edits; use `edited_pts_ns` for the former edit-adjusted timeline. Container timestamp
  arrays are read-only.
- Remove the sensor library's `utils.timestamps` module and its `read_timestamps_ns` and
  `write_timestamps_ns` NPY serialization APIs. `CameraSensor` still accepts caller-supplied
  in-memory sensor timestamp arrays.
- Consolidate `di-check` and `di-session` into the config-driven `di` tool. Run
  `pixi run -e di di <config.yaml>` with one file or session in `input.sessions`; move measurement,
  threshold, storage, and credential options into the shared `data-integrity` config.
  Rename `input.index_manifest_uri` to `input.mp4_index_uri`. A configured manifest that cannot
  be read now fails the run instead of silently falling back to media reads.
- Default data-integrity checks to `checks.camera_alignment_fields: [eof_ns]`. Streams without
  a recorded EOF clock are errors unless another clock is explicitly listed; use
  `[eof_ns, edited_pts_ns]` to permit container PTS. Recorded EOF/SOF/MOE must come from a usable
  index; unindexed streams can read container PTS only when explicitly selected. Timestamp NPY
  sidecars and derived-clip marker files are no longer consulted.
- Advance the data-integrity store to schema version 4 with per-session `num_unreachable`.
  Older session stores cannot accept new session rows or produce session rollups; remeasure
  into a fresh store root so coverage belongs to the same run as its measurements.
- Move `video-cut` to shared append publication, with one atomic publication per selected set
  of sources. Rename `execution.sources_per_checkpoint` to `rows_per_checkpoint` and
  `spans_per_fragment` to `rows_per_fragment`, move `probe_cpus` under `execution.fixed_stride`,
  and remove `probe_mode`. Empty plans and terminal failures become source outcome rows with
  null `span_id`; filter on `span_id IS NOT NULL` when reading spans. Earlier span tables and
  recovery workspaces require a new output location.
- Move `robot-action-split` to shared append publication. A work item is one source chunk, which
  downloads once and stages one outcome; each run publishes one selection of at most
  `execution.max_items` chunks atomically and resumes interrupted work from checkpoints, so rerun
  while `remaining_items` is nonzero or null. Terminal errors become clip rows with null
  `clip_uri` and `action_data_uri` and a non-null `error_stage`, replacing `errors.json` and
  `run_summary.json`; the clip table adds `chunk_id`, `chunk_mp4_uri`, `data_parquet_uri`,
  `error_stage`, and `error_message` and drops `record_schema_version` and
  `media_contract_version`. Remove `execution.output_storage_profile`,
  `clips_per_publish_batch`, `max_segments_per_batch`, `ray_data`, `storage_attempts`, and
  `cut_attempts`; `execution.storage_profile` now serves the outputs and the new
  `input.storage_profile` the source datasets. `output.lance_uri` and the new
  `output.staging_root_uri` default under `output.media_root`. The table is bound to its split
  settings and `output.media_root`, and finished clips must reference payloads beneath that root,
  so moving the media root needs a new table. Existing clip tables are refused;
  write to a new output location. The run summary replaces `total`, `succeeded`, `failed`, and
  `outcomes` with the shared append summary, whose `errors` counts failed chunks, plus
  `failed_clips` and `failed_clips_by_stage`. An unregistered `source_dataset` with
  `action_format: bin` now fails config validation.
- Rename `execution.parquet_rows_per_file` to `execution.rows_per_checkpoint` in
  `video-transcode`, `video-embed`, and `video-caption`. Shared recovery stages results as Arrow
  IPC and uses a new workspace layout; earlier unfinished workspaces are not resumed. Start
  with fresh staging and rerun pending work. Compatible captions already published by the
  former fragment-by-fragment implementation remain reusable.
- Publish `video-caption`'s entire selected set of fragments in one Lance transaction. Set
  `execution.max_fragments` to make smaller selections visible sooner, and rerun while
  `remaining_fragments` is nonzero. Shared append recipes use `execution.max_items` and
  `remaining_items`; a resumed append run may report an unknown remaining count until the next
  discovery pass.
- Remove the `size_check` argument from `copy_model_weights`. Existing destination files are
  now always compared by size: matching files are skipped and differing files are replaced.

### Added

- Decode streaming camera frames directly from indexed sample byte ranges, using the selected
  track's source decoder headers. Accept supplied indexes or build them lazily, and sample
  across successive windows while retaining only the last selected RGB frame for repeats.
- Add `cosmos3_super` to `multimodal-caption`, supporting every context mode through the native
  Cosmos3 vLLM executor. Stage its model weights explicitly before running.
- Add `ego_trajectory_absolute_poses_with_relative_motion` caption context, combining absolute
  poses with forward, left, and upward displacement and heading change from the initial pose.
  Require the explicit `context.ego.pose_convention: rfu_body_local_enu_v1` declaration for
  sources whose body-axis convention is known.
- Add a lightweight `di` Pixi environment for Linux and Apple Silicon. Check one video or
  session without Ray using the same config as the distributed pipeline, with optional Lance
  persistence and configurable per-session stream concurrency.
- Add `execution.max_model_len` to `video-caption` to cap vLLM's request length for GPUs with
  less available KV-cache memory. A configured limit is part of the caption result contract.
- Add host setup and cleanup scripts to managed Slurm Ray through `runtime.host_setup_script`
  and `runtime.host_cleanup_script`, and to `slurm submit` through `--host-setup-script` and
  `--host-cleanup-script`. Setup runs before container import; cleanup is best effort.

### Fixed

- Prevent false data-integrity `PASS` results after partial reruns by tracking unreachable
  streams on each session measurement instead of borrowing coverage from earlier runs.
  Incomplete pipeline runs commit their available results and then exit with an error.
  Session alignment checks remain skipped, including on re-evaluation, when the cameras do
  not all report sensor timestamps.
- Fall back to full re-encoding in `smart_cut` when copied source packets are incompatible
  with the boundary encoder. Validate decoded frame counts and source-relative presentation
  timing, including the final duration when known, before accepting an output.
- Preserve the selected MP4 track and initialize indexed decoders from source `ftyp`/`moov`
  through libav, retaining codec parameters, pixel format, color properties, and stream side
  data. Recover MPEG-4 Part 2 frame dimensions from `stsd` when libav reports zero dimensions.
- Retain root-level videos when `mp4-index` discovers an S3 prefix containing both videos and
  nested prefixes.
- Give each Ray worker launched through `PixiRuntimeEnv` a private Transformers module cache,
  preventing concurrent imports from seeing partially copied custom model code. Model weight
  caches remain shared.
- Mount `local launch --pixi-path` workspaces at their original host path and run commands
  there, allowing Pixi to reuse host-installed environments without relocation errors.
- Request a Xenna autoscaling solve when a stage finishes in `STREAMING` or `SERVING` mode,
  so freed CPUs and GPUs can be reassigned without waiting for the periodic autoscale interval.

### Changed

- Stream `multimodal-split` media hashing and conditional uploads from local files, including
  multipart uploads for large S3 objects. Payload buffering stays bounded for whole-session
  outputs; frame indexes and timestamp metadata still scale with frame count.
- Use shared checkpoint selection and recovery for `video-cut`, `robot-action-split`, and
  `video-caption`. Resume saved work before discovering or selecting more input, and retry
  publication from durable results without repeating checkpointed processing. Enrichment
  recipes also accept `execution.max_fragments` to bound new publication selections.
- Stage shared recovery results as Arrow IPC to preserve canonical Arrow types, null
  fixed-size lists, field names, and metadata through checkpointing.
- Skip clip rows without a `clip_uri` in `robot-action-caption`'s work filter in both input
  scopes, and in the `embeddings` text modality, matching image.
- Share one media failure contract between `ffmpeg` and `smart_cut` in
  `cosmos_curator.next.media.failures`: terminal `MediaError` (`InvalidMediaError`,
  `UnsupportedMediaError`, `CutError`) only on positive evidence, and retryable `ProbeError` and
  `FFmpegRunError`, which the shared Ray runtime retries by name. `smart_cut` cut records carry
  `failure` instead of a stderr-derived flag, and `cut_plan` raises `MediaError` or `ProbeError`
  for its source instead of `ValueError`; it also accepts `on_cut` to consume each cut as it
  finishes. Video-cut and robot-action-split share the missing-or-archived source check in
  `cosmos_curator.next.utils.source_objects`.
- Upgrade Ray to 2.60.0, Lance (`pylance`) to 14.0.2, Cosmos Xenna to 0.6.0, and Pixi in runtime
  images to 0.84.0.
- Upgrade regular vLLM inference to vLLM 0.33.0 with PyTorch 2.14.0 and torchvision 0.29.0.
  Keep style transfer on the paired vLLM/vLLM-Omni 0.32.0 and PyTorch 2.13.0 stack, and bridge
  Ray Data LLM's multimodal imports to the newer vLLM chat utilities.
- Raise Python to 3.13.18 and update security baselines for OpenSSL, HTTP, authentication,
  serialization, and other dependencies. Upgrade image APT packages and remove bundled Nsight
  Compute when Nsight is disabled.
  Raise the `legacy-transformers` PyNvVideoCodec baseline to 2.2.4.
- Replace rclone with Python for local model-weight copies and remove rclone from runtime images.

### Documentation

- Document multimodal sensor input formats, camera clock selection, indexed decoding and
  episode outputs, shared append and enrichment recovery, and the updated data-integrity
  workflow. Explain B-frame curation risks and the limits of media validation.

## [2.9.0]

### Released

- 2026-10-15

### Breaking Changes

- Replace `multimodal-embedding`'s `video.camera_key` with `video.camera_keys`, accepting a
  nonempty list or `all` (the default). Results now include camera names in their keys by default;
  select one camera and set `output.tag_camera_key: false` to retain untagged field names.
  Earlier episode-only staging and checkpoints are not migrated.
- Move `mp4-index` metadata and frame indexes from Arrow sidecars into `manifest.lance`, with
  record schema version 7. Update consumers to read the nested `metadata` and `frames` fields
  and allow null box metadata that PyAV does not report. Create a fresh manifest dataset for
  existing outputs; existing `moov`/`moof` caches remain reusable.
- Rename `video-transcode`'s `execution.spans_per_checkpoint` to `execution.parquet_rows_per_file`.
  Shared recovery changes transcode field metadata and publication receipts, and replaces both
  transcode and `video-embed` staging layouts. Existing transcode outputs and earlier recovery
  workspaces have no automatic migration; rebuild affected outputs with fresh staging.
- Default managed Slurm Ray head allocations to exclusive nodes and advertise their allocated
  resources for application work. Set `slurm.head.exclusive: false` to retain shared-node CPU
  and memory requests; `cpus` and `memory` are ignored for exclusive allocations.

### Added

- Embed multiple cameras in one `multimodal-embedding` run through shared model actors, with
  per-camera checkpoints and one atomic publication of all selected camera results. Adding a
  camera reuses already-published results for other cameras.
- Extend fragmented MP4 indexing to multiple frames per fragment. Add custom UUID-box parsing
  hooks, optional camera timing fields, and validation of frame byte ranges against source size.
- Add `input.index_manifest_uri` to `data-integrity` and `--index-manifest` to its standalone
  CLIs to reuse `mp4-index` timelines without scanning each covered video. Record container
  decode-timestamp provenance when sensor timestamps are absent, and fall back to media reads
  for missing, unusable, or size-mismatched index records.
- Add `HesaiLidarParser` for calibrated Pandar128E3X UDP decoding into full-sweep point clouds,
  including intensity, ring IDs, and per-point sensor timestamps.
- Run managed Ray workloads on the Slurm head, including GPU work, and allow `worker_lanes: 0`
  for head-only runs that can add workers later. Head and worker resource requests are independent.
- Accept registry image references in managed Slurm Ray configs and add
  `slurm.worker.max_lane_allocations` to cap renewal arrays on clusters with job-count limits.
- Add opt-in OTLP metrics export around config-backed pipeline runs through
  `COSMOS_CURATOR_OTLP_METRICS_PUSH`, with a configurable push interval.

### Fixed

- Select re-encoded `robot-action-split` frames by source presentation timestamps and verify
  the selected range, preventing shifted clips when seeking MPEG-TS sources or reordered frames.
- Resolve local `file://` paths consistently in `multimodal-split` preflight, discovery, and
  sensor reads, including `file://localhost` paths.
- Validate GPS protobuf fields without the removed `FieldDescriptor.label` API, restoring
  compatibility with current protobuf descriptors.
- Clear inherited `PIXI_WORKSPACE_*` activation variables in Slurm launches so container
  commands do not use the launcher's host workspace.

### Changed

- Adopt shared checkpointing and recovery for `video-transcode` and `video-embed`. Resume saved
  selections across fresh clusters, appended fragments, and unrelated enrichment commits;
  retry publication from durable results without repeating checkpointed encoding or inference.
- Publish MP4 metadata, frame indexes, source summaries, and provenance together in Lance,
  allowing consumers to query video summaries without loading full frame arrays.
- Build `mp4-index` frame indexes with PyAV from extracted `moov`/`moof` boxes, supporting
  additional fragmented layouts without rereading source media when the boxes are cached.
  Stream selection, timestamps, and durations follow PyAV; UUID extensions retain box-walker
  indexing, with distinct extraction contracts for the two indexers.
- Upgrade Ray to 2.59.0. Local clusters started with `ray.init()` now enable token authentication by default.
- Upgrade Lance (`pylance`) to 13.0.0 and Pixi in runtime images to 0.82.0.

### Documentation

- Add a VITRA / EPIC-KITCHENS public sample guide, an annotation-to-LeRobot converter, and an
  example `robot-action-split` config for an end-to-end egocentric workflow.
- Document shared checkpoint recovery, multicamera embedding, PyAV frame indexing, MP4
  extensions and schemas, and managed Slurm Ray head execution.
- Refresh the quickstart around Curator Next recipes and canonical Lance outputs, and clarify
  pipeline execution and robot-action split configuration.

## [2.8.0]

### Released

- 2026-10-05

### Breaking Changes

- Reserve all `default`-prefixed `multimodal-caption` result keys for default prompts. Custom
  prompts must use an explicit `output.result_key` that does not start with `default`; existing
  results remain readable, but affected configs need a new key for further runs.
- Move the config-backed pipeline runtime, registry, and configuration modules from
  `cosmos_curator.client.pipeline_cli` to `cosmos_curator.pipelines` so they are available in
  runtime images. Update direct imports and `python -m` invocations; the `run-pipeline` Pixi task
  already uses `cosmos_curator.pipelines.pipeline_runtime`.
- Change `McapStreamSpec` constructor ordering to support optional schemas. Update positional
  callers to use keyword arguments for `topic`, `library`, `schema`, and `overwrite`.

### Added

- Add the checkpointed Curator Next `video-embed` recipe to enrich completed `video-transcode`
  clips with Cosmos-Embed1 vectors at 224p, 336p, or 448p. Use NVDEC decoding and GPU preprocessing,
  then publish selected results in one Lance transaction; captioning can run independently.
- Add `multimodal-embedding` to embed one selected camera per episode from `episodes.lance`
  with Cosmos-Embed1, including resumable inference, separate result keys for different cameras,
  and atomic publication of selected embedding results alongside existing captions.
- Add TransNetV2 scene cutting to `video-cut`, with configurable scene-duration limits,
  source-level checkpoints, PyAV decoding by default, and opt-in NVDEC GPU preprocessing.
  Changing the cutting method or decoder requires a separate output location.
- Add `mp4-index` for local and S3 videos, with reusable sensor-library MP4 parsing, Arrow
  frame-index and metadata sidecars, raw `moov`/`moof` artifacts, and a resumable Lance manifest.
  Declare the fragmented or nonfragmented container layout explicitly for each run.
- Add MCAP-backed `LidarSensor` with caller-supplied packet decoders, whole-sweep reads, and
  per-point timestamp window sampling. Support schemaless MCAP output and channel/file metadata.
- Add opt-in `output.tag_camera_key` to `multimodal-caption` so separate camera runs can retain
  distinct caption columns in the same episode table, with clearer result-key collision errors.
- Add `--gpus-per-node` to `slurm shell` and `slurm submit` for clusters requiring per-node GPU
  requests. It is mutually exclusive with `--gpus` and `--gres`.

### Fixed

- Stop Slurm image imports, shells, submitted jobs, and managed Ray clusters from inheriting
  restrictive login-node shell resource limits; compute-node limits and Slurm allocations apply.
- Default pushed image layers to gzip and recompress imported cache layers, preventing Enroot
  import failures when a build reuses zstd-compressed layers.
- Pad final TransNetV2 inference windows by repeating the last frame in the legacy splitters,
  correcting missing end padding. Scene predictions near the end of a source may change.

### Changed

- Cache cloud stream reads in aligned blocks to reduce repeated range requests during sensor
  indexing and data-integrity checks, especially for fragmented MP4 inputs.
- Upgrade vLLM and vLLM-Omni to 0.30.0, and add PyNvVideoCodec to `legacy-transformers` for
  GPU video embedding.
- Rename Pixi test tasks: `pytest` to `unit-test`, `pytest-fast` to `unit-test-fast`,
  and `gputest` to `gpu-test`. The unit tasks select `dev`; `pixi run -e <env> pytest`
  now runs the selected environment's executable without a task-name collision.
- Validate expected clip counts and output artifacts in Kubernetes GPU CI jobs, with per-job
  output paths to prevent stale artifacts from satisfying checks.

### Documentation

- Document video and multimodal embedding, MP4 indexing, and TransNetV2 cutting, including
  configuration, recovery, publication, and model-staging requirements.
- Add a multicamera AV split-and-caption guide and example configs for front, side, and rear
  camera selections, including ego-trajectory context and camera-tagged results.
- Document sensor-library MP4 parsing, cloud-read caching, and the LiDAR motion-compensation
  transform derivation; clarify Slurm GPU requests and resource-limit behavior.

## [2.7.0]

### Released

- 2026-09-21

### Breaking Changes

- Remove the Curator Next `video-split` recipe. Use [video-cut](docs/curator/design/curator-next-video-cut.md), then
  [video-transcode](docs/curator/design/curator-next-video-transcode.md), then `video-caption`;
  existing split tables require a fresh output or an explicit migration.
- Replace `EgoTrajectory.poses` with `positions_m` and `orientations_xyzw`, and update the
  ego-trajectory protobuf schema and mappings to position/quaternion fields. Update producers and
  mappings; matrix consumers can use `as_homogeneous_matrices()`.
- Require an explicit `NearestTimestampPolicy` for `EgoTrajectorySensor.sample()`. GPS sampling
  now requires `NearestTimestampPolicy` or `GpsInterpolationPolicy` instead of `NoSamplingPolicy`;
  use `read_all()` to retrieve unaligned source samples.
- Restructure `multimodal-split` configs around `sensors`, `video`, and `clip`. Update existing
  configs to the current template; complete episodes are published in `episodes.lance`.
- Advance the data-integrity store schema to version 3 with timestamp-source provenance. Older
  stores remain readable, but version 1 and 2 stores require a fresh root for new measurements.
- Enable Ray cluster authentication by default (`rayAuth.enabled: true`). Upgrading from a prior
  chart version may rotate the auth token and trigger a rolling restart. GitOps users (ArgoCD/Flux)
  can pin `rayAuth.token` to a stable value to keep renders idempotent. To restore the previous
  unauthenticated behaviour: `rayAuth.enabled: false`.
- Enable `networkPolicy.enabled` by default. NVCF deployments must set it `false`.

### Added

- Add checkpointed Curator Next `video-cut` and `video-transcode` recipes: plan fixed-stride spans
  in Lance, then encode and upload clips while preserving span rows for downstream enrichment.
- Implement `multimodal-split` execution for synchronized multicamera episodes with ego-trajectory,
  GPS, and IMU MCAP artifacts, durable recovery, and one canonical Lance row per complete episode.
  Add `clip.whole_session` for one unsplit episode from a single camera with no other sensors,
  and an opt-in container-PTS fallback when a camera's timestamp sidecar is missing.
- Add `multimodal-caption` with Qwen and Cosmos3 Nano model support, a selected camera per episode,
  optional ego-trajectory summaries or absolute poses, and checkpointed Lance publication.
- Add `robot-action-caption` for robot-action split outputs, including resumable inference and
  publication, configurable prompts, and deterministic work sharding. Preserve task descriptions
  in robot-action split output rows.
- Add checkpointing and staged publication to the Curator Next embeddings recipe so interrupted
  runs can resume without repeating durable embedding work.
- Persist session-level data-integrity measurements and verdicts alongside stream-level results,
  support re-evaluation from stored measurements, and add per-session stream glob selection.
- Add sensor timestamp provenance, GPS nearest-neighbor and interpolation alignment,
  ego-trajectory nearest-neighbor alignment, and Foxglove `PoseInFrame` mapping support.
- Add model-weight checksum collection and NGC verification commands, and validate NVCF model
  downloads against pinned checksums and transfer status.
- Add `networkPolicy.enabled` to the Helm chart: a NetworkPolicy that blocks all ingress to curator
  pods except Ray inter-pod traffic, with explicit allow-lists for the invocation port
  (`networkPolicy.allowInvocationFrom`) and the bundled OTel collector metrics scrape. Enabled by
  default for standalone clusters; NVCF deployments set it `false`.

### Fixed

- Reject path traversal in video and NVCF input/output paths, and constrain clip reads to configured
  input roots.
- Preserve Slurm and `srun` exit codes so failed workloads are reported as failures.
- Improve robot-action split discovery correctness and performance, including recovery discovery
  and output-profile handling.
- Prevent Ray Data from terminating long-running data-integrity jobs when no session finishes
  within the default progress timeout.
- Apply Azure bucket-name validation only to the bucket component, and relax S3 bucket validation
  for compatible storage providers.
- Remove vestigial headless-service vllm port mapping to dead targetPort 8001 (headless services
  do no NAT; the entry was unreachable and misleading).

### Changed

- Measure data-integrity timing metrics on recorded sensor timestamps when available, record the
  timestamp source, and skip cross-sensor session timing checks when the clocks are unsuitable.
- Upgrade vLLM and vLLM-Omni to 0.28.0, and Pixi in runtime images to 0.81.0.
- Run CPU Ray integration tests separately on Kubernetes, extend runtime test collection to
  Curator Next, and add parallel CPU unit-test execution with improved crash diagnostics.

### Documentation

- Document video cut/transcode, multimodal episode publication and captioning, and robot-action
  captioning, including checkpoint recovery and sharded execution.
- Update sensor-library and data-integrity documentation for timestamp provenance, GPS and
  ego-trajectory alignment, quaternion-based poses, and session-level store schemas.
- Document Helm authentication, network-policy configuration, and deployment upgrade requirements.

## [2.6.0]

### Released

- 2026-09-03

### Added

- Add the Curator Next `curation` recipe for embedding-based clustering, de-duplication, and
  fairness-balanced selection, plus `video-captioning` and `embeddings` (text/image/action)
  pipelines.
- Add a Ray Data data-integrity pipeline for AV sessions, an observation-timeline artifact, a
  forward-only streaming camera sensor, Foxglove GPS mapping, and structured `AlignmentError`
  handling for sampling windows.
- Add failure recovery for the egocentric (robot-action-split) pipeline so reruns resume from
  already-committed Lance fragments instead of reprocessing, incremental video split, and NVCF
  split benchmarks with OTLP telemetry.

### Fixed

- Stop ffmpeg subprocesses hanging under Ray 2.57, and fix xenna P2P chunk paths/body limits.
- Correct data-integrity handling of unreachable data, stale paths, and int64 overflow in
  sampling-distance comparisons; sampling windows no longer restrict source data eligibility.
- Fix pre-signed output temp-dir handling, generic artifactory lookups, and robot-action-split
  Lance fragment/schema issues.

### Changed

- Upgrade Ray to 2.58.0 and Cosmos-Xenna to 0.5.11.
- Retire `_cli_cloud.py` and relocate cloud-consuming sensor scripts out of `core.sensors`.
- Pipeline video split transcoding and uploads for improved throughput.

### Documentation

- Clarify extracted-frame ownership/embedding sampling and expected streaming camera decode
  workload; replace ticket IDs in comments with descriptive references.

## [2.5.0]

### Released

- 2026-08-20

### Breaking Changes

- Require Python 3.13 for package and standalone client installs; supported versions are now
  `>=3.13,<3.14`.
- Replace the shared `SamplingPolicy` on `SamplingSpec` with explicit per-sensor policies:
  - Use `NearestTimestampPolicy(max_delta_ns=...)` for timestamp-aligned sensors.
  - Use `NoSamplingPolicy` for sensors whose sampling is policy-independent.
  - Pass a policy to each sensor's `sample()` call, or a complete policy mapping to
    `SensorGroup.sample()`; the previous `sensor_overlap` policy check is removed.
- Move data-integrity workflow modules from `cosmos_curator.core.sensors.data_integrity` to
  `cosmos_curator.next.recipes.data_integrity`. Measurement, evaluation, and result primitives
  remain under the core namespace.
- Rename `cosmos_curator.core.sensors.data.trajectory_data` to
  `cosmos_curator.core.sensors.data.egotrajectory_data`; the `EgoTrajectory` class name is
  unchanged.

### Added

- Add `cosmos-curator slurm ray` for managed Ray clusters on Slurm, including config templates,
  schema validation and rendering, remote submission, elastic worker scaling, status, listing,
  and shutdown controls.
- Add the Curator Next `video-split` recipe for config-driven, fixed-stride MP4 splitting with Ray
  Data, deterministic S3 media output, Lance clip/source snapshots, and durable cross-run recovery.
- Add the Curator Next `multimodal-split` config and local/S3 recording-session discovery surface;
  this release discovers candidate sessions but does not yet split them into episodes.
- Add an optional Lance store for data-integrity measurements and verdicts, with local/S3 storage,
  append-only run tracking, and re-evaluation under new thresholds without rereading source media.
- Add preintegrated IMU data and sensor support, including pose resets, plus `EgoTrajectory` data,
  sensor, protobuf schema, and mapping support.
- Add embedded-video decoding for MCAP-backed camera sensors.
- Add configurable embedding sampling FPS and configurable caption-quality thresholds, and expose
  caption-quality flag counts and effective thresholds in split benchmark metrics.
- Add trace/span correlation fields to structured JSON logs and Helm support for exporting Ray logs
  and Prometheus metrics through standalone OTLP collectors.

### Fixed

- Improve Curator Next robot-action splitting after large-scale LeRobot runs by streaming and
  reusing source downloads, reducing memory pressure, and correcting `libopenh264` handling and
  subtask schemas.
- Release extracted frames after embedding and filtering consumers finish, avoiding retained frame
  memory on handled paths.
- Honor the configured S3 profile region when explicit credentials are used.
- Request the configured Slurm resources when importing container images.
- Validate data-integrity store paths before processing begins.
- Shorten managed Ray temporary paths to avoid Unix socket path-length failures.
- Avoid importing Ray at storage-module import time so storage helpers remain usable in lightweight
  client environments.

### Changed

- Add a Ray Data `flat_map` execution path for Curator Next robot-action splitting.
- Isolate vLLM-Omni and style-transfer dependencies in a dedicated `style-transfer` Pixi
  environment.
- Package the complete `cosmos_curator` module tree and non-Python assets in built wheels.
- Upgrade Cosmos-Xenna to 0.5.7, vLLM to 0.27.1, vLLM-Omni to 0.27.0rc1, PyTorch to 2.13.0,
  CUDA to 13.0.3, and Pixi in runtime images to 0.76.2.

### Documentation

- Add design documentation for managed Ray on Slurm, Curator Next video splitting, multimodal AV
  splitting, and the data-integrity Lance store.
- Expand sensor-library documentation for explicit sampling policies, preintegrated IMU data,
  ego trajectories, and MCAP video.
- Document structured-log trace correlation and Helm-based OTLP log and metrics export.

## [2.4.0]

### Released

- 2026-07-30

### Added

- Add opt-in OTLP metrics push for pipeline runs.
- Add sensor data-integrity tooling with configurable thresholds and interrupt handling, MCAP
  protobuf mapping support, and expanded sensor data/timeline support.
- Add the Curator Next robot-action-split recipe and supporting media/Lance utilities.
- Add a style-transfer stage.
- Add Slurm launch controls for dry runs, non-interactive execution, environment sourcing, and
  node-local mount preparation.

### Changed

- Reduce local Docker launch privileges and make Docker network selection explicit.
- Improve sensor data-integrity session checks with concurrent stream processing and bounded video
  index probes.
- Upgrade vLLM dependencies to 0.24.0.

## [2.3.0]

### Released

- 2026-07-30

### Breaking Changes

- Remove legacy NVCF `pexec`/`legacy_cf`, asset, and `clusterGroup` support; function invokes and
  status checks now use the direct invocation endpoints.
- Raise the Python baseline to 3.13.

### Added

- Add `--include-logs`/`--no-include-logs` support to NVCF `invoke-batch` status polling
  without requiring full downloads - useful for status checking loops.
- Add optional JSON log formatting for Ray worker and pipeline logs.
- Add the Ray Data caption judge pipeline and supporting config/reporting code.
- Add split-comparison summary histogram output and Lance metadata support.
- Add a `--xenna-streaming-scheduler` CLI option for selecting the saturation-aware streaming
  scheduler, plus benchmark wiring for that scheduler.

### Fixed

- Fix sensor video indexing/decoding for b-frame and open-GOP inputs.
- Improve GPU cleanup and `cosmos-xenna` actor teardown/setup behavior.
- Fix SeedVR import resolution.
- Apply Cosmos3 vLLM generation defaults, disable Qwen thinking by default, and handle truncated
  reasoning captions.
- Avoid dedup KMeans failures on small inputs.
- Align split-comparison windows with updated nanosecond metadata.
- Scrub launcher and Slurm-submit Pixi environment variables before dispatch.

### Changed

- Consolidate video pipeline frame extraction, motion-vector extraction, and clip metadata timing
  around `CameraSensor` and nanosecond timestamps.
- Default Ray Data captions to model preprocessing.
- Upgrade Ray to 2.56.0 and enable Ray Data map logical-memory and transient map-error retry
  settings.
- Upgrade vLLM dependencies to 0.23.0.
- Update FFmpeg, Starlette, PyArrow, CUDA dependency pins, and Pixi CUDA platform settings.

### Documentation

- Define the Cosmos Curator Next direction.
- Add sensor-library LiDAR data design documentation.
- Propose the Ray Data video workflow migration.

## [2.2.0]

### Released

- 2026-06-11

### Breaking Changes

- Remove legacy AV pipeline and PostgreSQL helper modules; see `Removed` for affected paths.
- Remove the `unified` Pixi environment; use `default` for stages and commands that previously
  selected `unified`.

### Added

- Add `cosmos-curator pipeline` config tooling for Ray Data pipeline configs:
  - `template` prints editable config templates.
  - `validate` checks resolved JSON/YAML configs.
  - `render` emits the canonical resolved config used for execution.
  - `schema` prints the supported config JSON Schema.
  - `presets list` and `presets show` inspect packaged presets.
- Add schema-validated Ray Data `video_split` configs with defaults, packaged presets, template
  profiles, strict field validation, and `--set` dotted-path overrides.
- Add split-comparison measurement schema and field-spec catalog for typed measure/evaluate flows.
- Add caption quality statistics to split benchmark summary metrics.
- Add shared caption embedding helpers for split-comparison measurement code.

### Fixed

- Reject invalid curator-side `uint8` video preprocessing configurations before execution.
- Force model-side preprocessing for Nemotron in the split pipeline.
- Centralize vLLM preprocess-mode handling across supported vLLM model wrappers.
- Return NVCF API response status codes when surfacing API errors.
- Improve image-build CI behavior and allow pre-commit setup to run on macOS.

### Changed

- Split Pixi tooling into narrower developer, tooling, cluster, runtime, and model-specific
  environments to reduce development-environment weight.
- Keep the Pixi developer environment slimmer by moving runtime-heavy dependencies out of the
  general dev feature.
- Reduce Slurm end-to-end CI inode usage.
- Update Ray Data split pipeline internals to execute through resolved config objects.

### Removed

- Remove the legacy AV pipeline package:
  - `cosmos_curator.pipelines.av` is no longer included.
  - The old AV pipeline reference documentation is removed.
- Remove PostgreSQL helper modules that supported the legacy AV pipeline:
  - `cosmos_curator.core.managers.postgres_cli` is no longer included.
  - `cosmos_curator.core.utils.db` is no longer included.
- Remove the `unified` Pixi environment after folding its common GPU-capable runtime dependencies
  into `default`.

### Documentation

- Add pipeline-config design documentation for schema-versioned config files and config tooling.
- Add Pixi environment design documentation for the split developer/runtime environment layout.
- Refresh deprecation and split-comparison design notes for the new config-driven and measurement
  workflows.

## [2.1.0]

### Released

- 2026-06-05

### Breaking Changes

- Make the split-pipeline aggregate caption artifact opt-in:
  - `v0/all_window_captions.json` is no longer written by default.
  - Use `--write-all-caption-json` or `write_all_caption_json: true` to emit it.
  - Remove the old `--no-write-all-caption-json` flag.
- Change image annotate filter toggles from `enable|disable` arguments to boolean flags:
  - Use `--semantic-filter` / `--no-semantic-filter`.
  - Use `--image-classifier` / `--no-image-classifier`.
- Replace Poetry-based development and package builds with Pixi and `setuptools-scm`:
  - `poetry.lock`, Poetry dependency groups, and `poetry build` flows are removed.
  - Package versions are now derived from Git tags.
  - Use `pixi run build` or `python -m build` for wheel builds.
- Remove the redundant `transformers` Pixi environment; use `default`, `legacy-transformers`, or
  `unified` as appropriate.

### Added

- Cosmos 3 omnimodel reasoner-head support for vLLM video captioning and VLM stages, with
  `cosmos3_nano` and `cosmos3_super` variants.
- Model registry entries for `nvidia/Cosmos3-Nano`, `nvidia/Cosmos3-Super`, and
  `BAAI/bge-small-en-v1.5`.
- Config-driven split-output comparison tool under
  `cosmos_curator.pipelines.video.split_comparison`, including:
  - summary, per-clip metadata, aesthetic score, motion score, caption-similarity, and MP4
    `VideoIndex` comparisons;
  - Ray Data execution for metadata and video-index comparison stages;
  - JSON and Lance report output;
  - a `--print-default-config` helper for bootstrapping comparison configs.
- `cosmos-curator slurm import-image` command for importing Docker/Enroot images through Slurm,
  with remote login-node support, output naming, overwrite control, and retries.
- Image annotate config-mode and NVCF execution support, including flat YAML and nested JSON
  payloads and an `invoke_image_annotate.json` example.
- Pixi task aliases for common runtime commands: `hello-world`, `model-download`, `video-pipeline`,
  and `gputest`.
- Cross-platform `dev-hooks` Pixi environment for pre-commit hooks, plus `nvtop` and `nvitop` in the
  developer environment.
- Storage helpers for resolving `smart_open` parameters and detecting missing local/S3 objects.

### Fixed

- Upgrade `cosmos-xenna` to v0.4.3 and harden vLLM captioning recovery when actors or vLLM
  `EngineCore` subprocesses die.
- Reap orphaned vLLM `EngineCore` processes before worker setup and add a liveness watchdog so wedged
  workers can be replaced by Xenna.
- Disable worker lifetime recycling for large Cosmos 3 sync vLLM stages to avoid GPU-memory
  collisions during replacement.
- Restore the hello-world pipeline launch path after the Pixi task and environment changes.
- Support image annotate in NVCF asset handling and presigned input/output ZIP workflows.
- Avoid rebuilding and uploading aggregate split-caption metadata for presigned outputs unless
  `write_all_caption_json` is enabled.
- Allow Docker utility tests and pre-commit setup to run on macOS by avoiding Linux-only runtime
  environments.
- Run the NVCF split benchmark as a package module so repository-root imports work correctly.
- Allow newer Click versions after the broken Click 8.3 pin was removed.
- Remove extra OpenCV runtime dependencies.

### Changed

- Build full Docker images with source-built PyAV/OpenCV wheels linked against the project FFmpeg,
  and patch the runtime Pixi lockfile to use those local wheels.
- Move package metadata to dynamic `setuptools-scm` versioning and add CI version-resolution jobs
  that fetch Git tags before builds.
- Replace Micromamba/Poetry CI setup with Pixi-based developer, test, wheel, Slurm, benchmark, and
  package-build flows.
- Rename model environment helpers from `conda_utils` to `pixi_utils`.
- Upgrade ruff to 0.15.15 and mypy to 2.1.0.
- Add `sentence-transformers` to the transformers feature for split-comparison caption embeddings.
- Isolate single-purpose web-triggered CI pipelines from the default job fan-out.
- Stream Slurm end-to-end job logs during CI.

### Removed

- Remove the old `cosmos_curator.pipelines.video.output_comparison` implementation and replace it
  with the new `split_comparison` package.

### Documentation

- Add split-comparison design documentation.
- Add release-versioning design documentation for tag-derived versions and changelog-backed releases.
- Add deprecation and default-change design notes.
- Refresh end-user and developer setup docs for Pixi, `devset.sh`, package builds, task aliases, and
  GPU monitoring tools.
- Document Slurm image import and cluster Enroot credential setup.
- Update split-pipeline references for boolean flags and optional `all_window_captions.json`.
- Clarify merge request assignee guidance.

## [2.0.0]

### Released

- 2026-05-27

### Breaking Changes

- Rename the project from Cosmos-Curate to Cosmos Curator:
  - Python imports and package paths move from `cosmos_curate` to `cosmos_curator`.
  - The command-line entry point moves from `cosmos-curate` to `cosmos-curator`.
  - The Helm chart path/name moves from `charts/cosmos-curate` to `charts/cosmos-curator`.
  - Examples, docs, and config paths now use `cosmos_curator` naming, including
    `~/.config/cosmos_curator/config.yaml`.
- Clean up split-pipeline CLI and config arguments:
  - Replace `--enable-sam3` with `--sam3` / `--no-sam3`.
  - Replace `--enable-event-captioning` with `--event-captioning` / `--no-event-captioning`.
  - Replace `--generate-cosmos-predict-dataset predict2` with the boolean
    `--generate-cosmos-predict-dataset`; JSON/YAML configs now use `true` or `false`.
  - Replace `--artificial-text-filter enable|disable` with
    `--artificial-text-filter` / `--no-artificial-text-filter`.
  - Replace `--video-classifier enable|disable` with `--video-classifier` /
    `--no-video-classifier`.
  - Remove the `--qwen-filter-*` and `--qwen-video-classifier-*` aliases; use
    `--vlm-filter-*` and `--video-classifier-*`.
  - Remove the unsupported `--qwen-use-async-engine` flag.
- Rename all-caps documentation filenames to lowercase kebab-case; update external links that
  target old branch-relative docs paths such as `docs/client/END_USER_GUIDE.md`.

### Added

- Qwen3.6-27B (BF16 and FP8) support for video and image captioning, registered as
  `qwen3_6_27b` and `qwen3_6_27b_fp8` variants.
- Ray Data support for Qwen captioning and TransNetV2 splitting.
- Split-output comparison tooling for summaries, captions, motion scores, and aesthetic scores.
- Run-level caption quality statistics for split-video outputs and heuristic caption quality flags.
- Video pixel budget override support for windowed vLLM captions.
- vLLM async and OpenAI backend support for SAM3 per-event captioning.
- Sensor-library overlap support, motion-vector data on `CameraSensor`, and a
  decoder-utils-compatible sampling grid.
- Interactive Slurm launch workflow.
- Pixi development tasks for linting, CPU tests, and the `cosmos-curator` CLI.

### Fixed

- Stabilize GPU stage autoscaling and upgrade `cosmos-xenna` to v0.4.2.
- Release GPU memory on stage teardown to prevent lingering CUDA contexts.
- Include the caption window end frame in CPU sampling and average caption tokens by window.
- Fix Slurm submit launches during pixi solves and guard `nvidia-smi` calls on CPU-only nodes.
- Repair client wheel packaging, including required storage utilities and clip-viewer assets.
- Serve `marked.min.js` locally in the clip viewer to avoid a CDN dependency.
- Avoid clobbering generated Dockerfiles during parallel CI builds.
- Pin `PyNvVideoCodec` to `>=2.0.4,<2.1` in the `unified` pixi environment for FFmpeg
  vulnerability remediation.

### Removed

- Remove deprecated `RemuxStage` class; remuxing remains handled inline by `VideoDownloader`.

### Changed

- Replace Slurm launch internals with a shell-based launch path and simplify submit defaults.
- Migrate vLLM async captioning to Xenna continuous mode and consolidate sync/async tuning through
  the vLLM plugin layer.
- Refactor the sensor library around `DataSource`.
- Include the `sam3` pixi environment by default.
- Build distribution-ready FFmpeg without H.264 support.
- Upgrade vLLM to 0.21.0, Ray to 2.55.1, Pixi to 0.68.0, and FFmpeg to `>8.1`.

### Documentation

- Add split-pipeline stage reference documentation.
- Refresh captioning contracts and metadata guidance.
- Add split-output comparison and Orca agentic orchestration design documents.
- Normalize documentation filenames to lowercase kebab-case.
- Clarify host CLI versus runtime container usage.
- Update MR description guidance.

## [1.4.0]

### Released

- 2026-05-01

### Added

- SAM3-based video object tracking, per-event VLM captioning, serialized SAM3 outputs, an example
  event pipeline, and a demo tool.
- Sensor library support for GPS, IMU, camera intrinsics, and camera extrinsics data.
- MP4 header validation utilities for video-index checks.
- Qwen3.5-27B support for image captioning.
- External OpenAI/Gemini endpoint support for image semantic filtering and classification stages.
- Async OpenAI/Gemini request handling with `batch_size`-controlled concurrency for image/video
  captioning and external filter/classifier stages.
- `exclusive_end_ns` support in `make_ts_grid` for half-open clip spans.

### Fixed

- Prevent Qwen from falling back to native-resolution inputs during resize.
- Isolate vLLM async per-window payload handling.
- Preserve model-variant-specific image filter errors.

### Changed

- Upgrade the `cosmos-xenna` Python package and submodule to v0.4.0.
- Add a dedicated `sam3` pixi environment for Segment Anything 3 dependencies.
- Include runtime prompt and config data files in built wheels.

### Documentation

- Reorganize curator documentation into design, guide, and reference sections.
- Add the interactive Slurm guide.
- Add GPS and IMU sensor-library design documentation.
- Update image pipeline documentation, including Qwen3.5 coverage.

## [1.3.0]

### Released

- 2026-04-27

### Added

- Image curation pipeline with semantic filtering
- Image embedding stages (Cosmos-Embed1, InternVideo2-MM, OpenAI-compatible) and image annotate pipeline
- Qwen3.5-27B support for vLLM video captioning
- OpenAI- and Gemini-compatible endpoints for image captioning, filtering, and classification
- Artificial-text detection stage for the video filtering pipeline (PaddleOCR-based)
- Sensor library (camera-only) with `SensorGroup`, mcap-based ingestion, and timestamp validation
- SeedVR-based upscaling stage
- Pipeline config files with NVCF-compatible JSON and YAML loading (`--config` for split/shard/dedup)
- Centralized pipeline argument validation via `common_pipeline_settings` and `shard_pipeline_settings`
- vLLM async captioning stage for higher captioning throughput (experimental — correctness
  issues are still being worked through; not recommended for production use)
- OpenTelemetry instrumentation for vLLM captioning
- Token-counting instrumentation to measure captioning throughput
- Caption status fields normalized across caption backends, with status-gated metadata writing
- Stage-replay validation that compares re-run output against the original recording
- S3 support for `stage-save` and `stage-replay`
- Ray Data hello-world pipeline and splitting pipeline MVP as an alternative engine alongside Xenna
- `--*-cpus-per-worker` knobs documented for CPU-constrained hosts
- Run local-launched container as the host user (including AD/SSSD/NIS UIDs) to avoid root-owned outputs
- Slim Docker image built alongside the full image, with auto-warmup honoring `--envs`
- Local Xenna build path in CI and per-pipeline Xenna overrides
- Fixed-stride coverage in the NVCF split benchmark matrix
- Real-inference smoke test for vLLM captioning health
- Upgrade to CUDA 13.0
- Upgrade vLLM to 0.19.0
- Upgrade Ray to 2.55.0 (with the `serve` extra)
- Upgrade cosmos-xenna to 0.2.3
- Bump `av` to `>=17,<18` and add the `mcap` dependency for the sensor library

### Fixed

- `SamplingGrid` produced incorrect windows for irregular grids
- `--execution-mode` CLI flag is now honored end-to-end
- Cosmos-Embed1 writes per-variant embedding directories
- Symlink the host pixi path so shebangs resolve inside the local-launched container
- Sensor library uses read-only views to avoid accidental buffer mutation
- Add Qwen3 preprocessing logic for filtering stages
- Use pre-built images for benchmark runs to avoid redundant builds
- Remove external storage dependency from `ImageSensor`
- Semantic filter updates and dedup pipeline input path cleanup
- Loosen Cosmos-Reason1 caption similarity threshold to reduce flakiness

### Changed

- Replace `CurationPhase` / `PipelineBuilder` with factory functions (`*_builders.py`); the
  `phase_interface` module and per-pipeline `phases.py` files are removed
- Add `config: VllmConfig` parameter to `VllmPlugin.make_llm_input` for image vs video
  modality selection; subclasses must update their signature
- Switch CI Slurm and k8s GPU jobs to the slim image with in-container `pixi install` and
  `pixi run --as-is`
- Change CI NVCF backend
- Normalize the `SamplingGrid` API and make sampling windows explicit (no sentinel boundaries)
- Update semantic filter stages to use `VllmCaptioning`
- Add a CPU-only Paddle option for the `unified` env
- Pixi lockfile refreshed for CVE coverage
- Add notice and disclaimer to README and Docker image

### Documentation

- Speed-of-light design doc for captioning throughput, with refined SOL baseline methodology
  using `vllm bench` as the reference
- Refined Ray Data runner design with the first implementation slice
- Document `--*-cpus-per-worker` tuning knobs
- Add `--squash-before-merge` to MR guidelines

## [1.2.2]

### Released

- 2026-03-24

### Added

- `--slim` flag and `--pixi-path` for lightweight image builds
- `--transcode-max-output-frames` to limit clip frame count
- OpenAI-compatible endpoint for video embedding
- Pre-populate timestamps on `Video` during download
- Multistage Docker builds to reduce container image size
- Docker buildx cache for faster image builds
- Set vLLM `performance_mode` for improved inference throughput
- Upgrade vLLM to 0.17.1
- Upgrade Ray to 2.54.0
- Upgrade cuML to 26.0.2
- Upgrade cosmos-xenna to 0.2.1
- Upgrade Python to 3.12.13

### Fixed

- Remove pycuda dependency, use PyNvVideoCodec built-in context
- Purge `filtered_clips` in `MetadataWriterStage` cleanup
- `Video.get_major_size()` should include filtered clips
- Type mismatch for `qwen-gpus-per-worker`
- Remove syntax warnings in stages
- Pin `importlib-metadata` to avoid version conflicts
- Output built Docker images to the local Docker image store
- Remove vllm from local extra to eliminate litellm from lock file
- Update type annotations for AV pipeline

### Removed

- `ffmpeg_gpu` decode mode

### Changed

- Replace FFmpeg source build with conda-forge package
- Remove support for [Phi-4](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) captioning to keep a
  security floor of `pillow>=12.1.1` (GHSA-cfh3-3jmp-rvhc)

### Documentation

- Add batch processing guide for large video sets
- Add slim image design doc

## [1.2.1]

### Released

- 2026-03-10

### Added

- Separate OpenAI endpoints for caption and enhance stages
- Build CPU-only ffmpeg by default for LGPL-compatible images
- Allow `QwenVideoClassifier` stage to be configurable

### Fixed

- Fix tracing flush lifecycle and embed profiling inside pipeline functions
- Always use `docker buildx build` to avoid legacy builder errors
- Defer `flush_tracing()` until after traced span exits to prevent closed-file ValueError

### Changed

- Fold `RemuxStage` into `VideoDownloader`

## [1.2.0]

### Released

- 2026-03-04

### Added

- Composable pipeline API via `CurationPhase` and `PipelineBuilder` for declarative pipeline construction
- OpenAI-compatible API captioning stage for using external LLM endpoints
- LazyData for zero-copy split-field pipeline transport, reducing memory overhead
- Automatic CPU and memory profiling for all pipeline stages
- Stage replay for re-running individual stages without full pipeline re-execution
- Unified write abstraction for local and remote storage
- Multi-camera splitting pipeline (data model, task creation, download/remux, frame extraction, clip transcoding, clip
  writer, and summary writer)
- ARM64 CLI and container build support
- GB200 support for loading Qwen3-VL-235B
- Optional Ray token authentication
- Upgrade vLLM to 0.15.1
- Upgrade cosmos-xenna to 0.2.0
- Upgrade ffmpeg to 8.0.1
- `QwenVideoClassifier` stage for video classification using Qwen VL
- Remove flash-attn dependency in favor of PyTorch SDPA

### Fixed

- **Critical: fix caption ordering bug in inflight batching.** When inflight batching was enabled (the default),
  captions could be assigned to the wrong videos. The bug was introduced in v1.1.5, was dormant in v1.1.6 (inflight
  batching temporarily removed), and has been active in v1.1.7–v1.1.11. If you used VLM captioning with any of those
  releases, captions may be mismatched. Upgrade to v1.2.0 and re-run affected captioning jobs.
- Enforce exact `--limit` semantics for storage listings and add `num_input_videos_selected` metric
- Reset `LazyData.nbytes` on drop and eliminate `tobytes` copy in upload path
- Update conda environment name from `vllm` to `unified` in Qwen filter stages
- Harden NVCF split benchmark retries and count validation
- Resolve Docker build failures from NVIDIA wheel timeouts and file permissions
- Check for remote mounts in `curator_submit`
- Handle clips with no stream
- Pin setuptools<81 to preserve `pkg_resources` for ngcsdk
- Add minimum version constraints for typer dependency
- Ensure `split_video_into_windows` returns equal-length lists

### Documentation

- Add Ray Data runner design document
- Update end user guide

## [1.1.11]

### Released

- 2026-01-09

### Known Issues

- **Caption ordering bug:** Inflight batching (enabled by default) can assign captions to the wrong videos. Fixed in
  v1.2.0.

### Added

- Add support for Cosmos-Reason2-8B as an alternative VLM captioning model
- Conform shard pipeline output folder name to include duration
- Add configurable sharding parameters to the video shard pipeline
- Add a Ray Data-based hello world pipeline example

## [1.1.10]

### Released

- 2025-12-18

### Known Issues

- **Caption ordering bug:** Inflight batching (enabled by default) can assign captions to the wrong videos. Fixed in
  v1.2.0.

### Added

- Improve sharding pipeline input gathering time
- Release new helm chart 2.2.1 that improves robustness of metrics collection
- Add support for Lance outputs for clips and embeddings
- Upgrade python from 3.10 to 3.12
- Add FP8 variant of Qwen3-VL-235B which can run on 4x H100s
- Add FP8 variant of Qwen3-VL-30B which can run on a single 48GB GPU
- Upgrade cosmos-xenna to 0.1.8 with support for online-serving mode

### Fixed

- Local launch CLI when specifying GPU list
- Parquet output format for Cosmos Dataset Search (CDS)
- Race condition with --copy-weights-to by passing it only to the model captioning stage but not the prepare stage
- Upgrade vllm in develop environment to match what is used inside container
- Remove async engine code in qwen_vl
- Fix Qwen3-VL models regarding pre-processing

## [1.1.9]

### Released

- 2025-12-08

### Known Issues

- **Caption ordering bug:** Inflight batching (enabled by default) can assign captions to the wrong videos. Fixed in
  v1.2.0.

### Added

- Add support for Qwen/Qwen3-VL-235B-A22B-Instruct
- Save model_input tensor input as pngs
- Wire vllm sampling params into splitting cli
- Switch enhance captions to OpenAI V1 Responses API
- Expose setup_on_node in stage_interface

### Fixed

- Fixed Nemotron-Nano VL as the captioning algorithm.
- Upgrade vllm to 0.11.2 and add metadata field to fix nemotron-nano-v2-vl
- Replace softprops/action-gh-release with gh release command
- Nemotron: change VideoMetadata to dict, model_does_preprocess=True
- Fix a bug in windowing which made us always lose 1 frame
- Bump ray version, unset vars not used in CI
- Dimensions aligned to i4
- Race condition in --copy-weights-to

## [1.1.8]

### Released

- 2025-11-17

### Known Issues

- **Caption ordering bug:** Inflight batching (enabled by default) can assign captions to the wrong videos. Fixed in
  v1.2.0.

### Added

- Nemotron-Nano-12B-v2-VL as an alternative VLM captioning model
- Gemini API as an option for video captioning
- Improved helm chart to simplify vanilla k8s deployment
- Upgraded cosmos-xenna to 0.1.7 for better scalability
- Significantly improved test coverage

### Fixed

- Fixed a bug in clip windowing utils which caused wrong caption for later windows within a clip
- Allow underscore in S3 bucket name
- Set cudagraph mode to piecewise for Qwen-based VL models to mitigate failure with illegal memory access
- Improved exception handling in vllm-captioning stage setup and process

### Documentation

- Added documentation
  for [vllm_interface](https://github.com/nvidia-cosmos/cosmos-curate/tree/main/docs/curator/design/vllm-interface.md)
  which simplifies the integration of new vLLM-powered VLMs for captioning.

## [1.1.7]

### Released

- 2025-10-30

### Known Issues

- **Caption ordering bug:** Inflight batching (enabled by default) can assign captions to the wrong videos. Fixed in
  v1.2.0.

### Added

- Azure OpenAI API as an option to enhance captions
- Increased test coverage for vllm_interface to 100%
- Azure Blob Storage support for Slurm deployments
- Support multipart result zips
- Update python version to 3.10.19
- Retry vllm captioning on engine failure

### Fixed

- Switch torch package to pypi in unified
- Resolve hello_world pipeline execution with transformers
- vLLM stage 2 captioning bug

## [1.1.6]

### Released

- 2025-10-16

### Added

- An example workflow script to operate X nvcf function to run M jobs
- Upgrade vllm to 0.11.0
- Upgrade transformers to 4.57.0
- Agent context files for Codex, Claude, and Gemini
- Runner abstraction for pipeline execution
- Increase test coverage

### Fixed

- Allow extra environment variables to be passed to the pixi runtime env
- Let slurm env setting override defaults inside container
- Remove dependency on pynvml
- Remove `max_seq_len_to_capture` from vLLM engine creation
- Improve the speed for final summary generation
- Downgrade click dep version to fix ray and revive e2e nvcf test

## [1.1.5]

### Released

- 2025-09-26

### Known Issues

- **Caption ordering bug:** Inflight batching (enabled by default) can assign captions to the wrong videos. Fixed in
  v1.2.0.

### Added

- Upgrade to [cosmos-xenna 0.1.6](https://pypi.org/project/cosmos-xenna/0.1.6/) for improved performance.

### Changed

- Update default parameters for stages' cpu resource requests for higher throughput

## [1.1.4]

### Released

- 2025-09-17

### Added

- Add [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) as an option for `EnhanceCaption` stage.
- Enable batching for internvideo2 embedding stage for improved throughput.
- Upgrade to [cosmos-xenna 0.1.5](https://pypi.org/project/cosmos-xenna/0.1.5/) for improved performance and stability.

## [1.1.3]

### Released

- 2025-09-08

### Added

- Release Grafana dashboard for pipeline monitoring.
- Add inflight batching for VLM captioning throughput.

### Changed

- Merge `video-splitting` env into `unified` env.
- Improve Slurm instructions.

## [1.1.2]

### Released

- 2025-08-28

### Added

- Upgrade to [cosmos-xenna 0.1.3](https://pypi.org/project/cosmos-xenna/0.1.3/) for improved scalability and
  observability.
- Enable Semantic Deduplication on Ray and improve IO efficiency for improved throughput.

## [1.1.1]

### Released

- 2025-08-13

### Added

- Add stage2 caption support to VLLMCaptionStage
- Add Nsight Systems for CUDA profiling

### Fixed

- Avoid unnecessary post-install docker layers
- Pin Ray to the same version for both pixi and poetry
- Update slurm cli to work with pixi

## [1.1.0]

### Released

- 2025-08-12

### Added

- Use [pixi](docs/developer-guide.md#working-with-pixi-environments) to manage environments inside container image
- Use absolute URL for [cosmos-xenna](https://github.com/nvidia-cosmos/cosmos-xenna) submodule; PLEASE run
  `git submodule sync` after pulling update
- Support for [Cosmos-Reason1](https://github.com/nvidia-cosmos/cosmos-reason1) as an alternative model for captioning
- Support for running [Phi-4](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
  with [vLLM](https://docs.vllm.ai/en/latest/)

### Fixed

- Suppress warnings to make log more readable
- Make `/dev/shm` (and hence Ray object store) a fraction of system memory in local mode.

## [1.0.2]

### Released

- 2025-07-28

### Added

- Support for using multiple GPUs in captioning stage to enable large models
- Support for generating dataset to
  post-train [Cosmos-Predict2](https://github.com/nvidia-cosmos/cosmos-predict2/blob/main/documentations/post-training_video2world.md)
- Support for [Phi-4](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) as an alternative model for captioning

### Fixed

- PyNvCodec path for video decoding by fixing NVIDIA_DRIVER_CAPABILITIES env var
- CLI to import existing NVCF functions

## [1.0.1]

### Released

- 2025-07-11

### Added

- Multi-camera AV video split and caption pipelines
- Semantic-deduplication pipeline
- Support for [Cosmos-Embed1](https://research.nvidia.com/labs/dir/cosmos-embed1/) embedding model
- Support for using pre-signed URLs as input and output paths

### Fixed

- Splitting & transcoding accuracy for MPEG-TS files

### Changed

- Update required python version from 3.10.14 to 3.10.18

### Security

- Upgrade base image and packages to mitigate security vulnerabilities

## [1.0.0]

### Released

- 2025-06-11

### Added

- Initial version
