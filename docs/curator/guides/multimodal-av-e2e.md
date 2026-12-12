# Multimodal AV: aligned episode workflow

Use the current [multimodal-split recipe](../../../cosmos_curator/next/recipes/multimodal_split/README.md)
to create schema 6 / media 10 source-window episodes with standalone camera and MCAP indexes.
Captioning and CoC consume those outputs. Embedding still requires aligned episodes.

## Historical aligned workflow

The commands below require an earlier aligned-split release and are retained for existing embedding workflows.
They do not describe current split outputs or current caption input compatibility.

Turn recordings into episodes, then add captions and video embeddings. Run `multimodal-split` to publish one
`episodes.lance` table, inspect its rows and media, then run `multimodal-caption` and `multimodal-embedding` on that table.
Each caption run selects one camera through the required `context.camera_key`; separate runs add their results
to the existing episode rows. One embedding run can select multiple cameras or `all`, producing a separate vector
and metadata pair for each camera. Embedding reads the episode MP4s directly and can run before or after captioning.

This guide captions three representative selections: a front view with the default prompt, a non-front `video_only`
view, and a rear view with Ego context. The embedding example selects the front and side views together; use `all`
to include the rear view too. Each camera is embedded independently.

Split outputs contain `episodes.lance` and per-camera MP4, `.mp4.index.arrow`, and `.mp4.index.lance` payloads.
They produce no timestamp NPY files. Camera descriptors point to the output index, which records both the
regular alignment grid and selected source-frame timestamps, including repeats. Use a fresh output root for
this format (record schema 3, media contract 6); previous sidecar-based episode datasets are incompatible.
For downstream frame/timestamp reads:

```python
from cosmos_curator.next.recipes.multimodal_split.output_index import open_episode_camera  # aligned-split release

with open_episode_camera(episode_row, "front_wide") as window:
    for alignment_ns, source_ns, pixels in window.frames():
        ...
```

## Prepare recordings and configs

Start with [the split example](../../../examples/multimodal-multicamera-aligned-split.yaml). Its three-camera map is
illustrative: **enumerate every camera in your own rig**, including cameras you will not caption or embed. Make every
camera and the Ego source required so incomplete spans cannot become canonical rows. Adapt filenames and keys to your
source layout, for example:

```text
recordings/
  source-001/
    recorder-01/
      front.mp4
      side.mp4
      rear.mp4
      egotrajectory.mcap
```

For Ego captioning, produce the index with a recorder-specific
[`Mp4IndexExtension`](../../../cosmos_curator/next/recipes/mp4_index/processing.py)
that decodes recorded camera timestamps into the shared EOF/SOF/MOE columns. The ordinary
`mp4-index` recipe leaves those columns null; it does not recover recorded timestamps or
synthesize them from container PTS. See the [indexing contract](../design/curator-next-mp4-index.md#frame-indexing).
Point `input.mp4_index_uri` at the resulting manifest:

```yaml
input:
  input_path_prefix: s3://example-bucket/recordings
  mp4_index_uri: s3://example-bucket/mp4-index/manifest.lance
```

Sessions and configured sensor patterns are still discovered from `input_path_prefix`.
Every resolved camera must have exactly one current manifest record at its normalized
media location. The splitter checks the source size before using that record. Missing,
ambiguous, malformed, or stale records fail planning for that sensor; an unreadable,
missing, or incompatible manifest fails the run. Size equality does not detect a
replacement with the same byte length. Keep the source media and the supplied manifest
immutable during the run and across retries into the same output dataset.

Each camera accepts an ordered `camera_alignment_fields` list, defaulting to `[eof_ns]`:

```yaml
sensors:
  front:
    sensor_type: camera
    uri_pattern: '*/camera_front.mp4'
    camera_alignment_fields: [eof_ns, moe_ns, sof_ns]
```

The first complete indexed column serves the entire video; missing or masked
columns fall through without mixing clocks per frame. Invalid available timelines
remain failures, as do malformed indexes (including partially populated EOF).
The selected timeline must increase and contain one value per indexed frame.
`pts_ns` means container PTS before playback edits; `edited_pts_ns` applies supported
edit-list shifts. Recorded EOF/SOF/MOE retain `timestamp_source: sensor`; selecting
either PTS field marks the episode `container_pts`. `clip.json` records the chosen
field per camera. These settings do not map container PTS into a shared sensor clock.

For video-only captioning or embeddings, an ordinary `mp4-index` manifest can be used with
`camera_alignment_fields: [pts_ns]` (or `[edited_pts_ns]`) on each camera. These episodes
have `timestamp_source: container_pts` and cannot be used for the rear Ego-caption example below.

`input.mp4_index_uri` is required. Timestamp NPY sidecars are not read or written;
existing `.timestamps.npy` files are ignored even if malformed. Recorded camera
timestamps must be supplied through the index. For Ego captioning, verify that the
selected indexed sensor timestamps use the same clock as the Ego MCAP's `log_time`.

The manifest does not record packet discard flags; only use indexed inputs whose
samples correspond one-to-one with decoded frames. The forward-only decoder still
reads the source media once to produce clips; it does not repeat index extraction.
Changing the manifest input changes the recovery contract, so use a new
output dataset when switching an existing run to a different index input.
The ordered list replaces `allow_pts_fallback`; existing boolean configs must be
updated, and outputs from the previous split contract require a fresh output dataset.

Ego captioning requires recorded sensor timestamps, a `foxglove.PoseInFrame` MCAP topic, and episodes no longer than
10 seconds. Range overlap does not prove
physical camera-to-Ego clock equivalence or pose quality. Verify source clocks and coordinate meaning separately.
The example uses topic `/egotrajectory` and frame label `clip_local_enu`; adapt these to your source. The frame label
does not transform coordinates or verify a vehicle convention.

The example starts at 10-second spans, 30 fps, a 50 ms video tolerance, and 4M bitrate. These are configurable
starting values. `whole_session: false` is required for a multicamera or camera-plus-Ego rig. See the
[episode publication design](../design/multimodal-av-episode-publication.md) for input and completeness rules.

From the checkout, set your image tag and absolute host paths, then copy the examples into the local workspace.
Run the following commands in the same shell:

```bash
CURATOR_IMAGE_TAG=your-image-tag
CURATOR_RECORDINGS=/absolute/path/to/recordings
CURATOR_CURATED=/absolute/path/to/curated
CURATOR_WORKSPACE="${COSMOS_CURATOR_LOCAL_WORKSPACE_PREFIX:-$HOME}/cosmos_curator_local_workspace"
mkdir -p "$CURATOR_WORKSPACE" "$CURATOR_CURATED"
cp examples/multimodal-multicamera-*.yaml "$CURATOR_WORKSPACE/"
```

Edit these workspace copies for your rig. The examples use container paths: recordings at `/data/recordings` and
output under `/data/curated`. In every caption and embedding config, set `input.episodes_lance_uri` to
`<split output.path>/episodes.lance`; the examples already use `/data/curated/full-rig/episodes.lance`.
Set the embedding example's `video.camera_keys` to a list of views or `all`. Every selected camera must exist in every
episode. The example uses Cosmos-Embed1 at 336p and a batch size of four camera videos.

Choose the result keys before launching captions:

- Enable `output.tag_camera_key: true`, as the examples do, to keep selected-camera results separate.
- With tagging off, an omitted result key resolves to `default`. A second camera using that key with the same model
  and context fails closed; assign distinct keys before the first run.
- Tagging requires camera characters in `[a-z0-9_]` and a composed key of at most 48 characters. For uppercase
  letters, dots, dashes, or excessive length, turn tagging off and supply an explicit valid result key.
- Custom prompts need a base key that does not start with `default`, which is reserved for default-prompt results.
- Custom `video_only` templates need zero literal `{ego_trajectory_context}` sentinels; custom Ego templates need
  exactly one.
- Model and context already distinguish results. Retaining another sample with the same model/context needs a fresh
  base `output.result_key`, such as `run2`, on the existing episode rows.

See the [captioning design](../design/multimodal-av-captioning.md#public-configuration) for full configuration rules
and its [result contract](../design/multimodal-av-captioning.md#result-contract) for schema, provenance, collisions,
and recovery.

Embedding defaults to the same `<base_result_key>_<camera_key>` tagging rule. Its `default` base key can coexist with the
caption examples because embedding and caption fields have distinct names. For a single view, use
`video.camera_keys: [front_wide]`; that form also allows `output.tag_camera_key: false` with a valid base result key.
Multiple views and `all` require tagging, and effective keys must follow the documented key grammar.
See the [embedding design](../design/multimodal-av-video-embedding.md) for configuration and result contracts.

Validate the edited workspace copies:

```bash
pixi run -e dev cosmos-curator pipeline validate "$CURATOR_WORKSPACE/multimodal-multicamera-split.yaml"
pixi run -e dev cosmos-curator pipeline validate "$CURATOR_WORKSPACE/multimodal-multicamera-front-caption.yaml"
pixi run -e dev cosmos-curator pipeline validate "$CURATOR_WORKSPACE/multimodal-multicamera-side-caption.yaml"
pixi run -e dev cosmos-curator pipeline validate "$CURATOR_WORKSPACE/multimodal-multicamera-rear-ego-caption.yaml"
pixi run -e dev cosmos-curator pipeline validate "$CURATOR_WORKSPACE/multimodal-multicamera-embedding.yaml"
```

## Prepare the runtime

Use a full (non-slim) image built from this checkout. See the
[local launcher guide](../../client/end-user-guide.md#quick-start-for-local-run) for image and host setup.
The complete workflow needs `default`, `model-download`, and `legacy-transformers`; embedding preparation and inference
run in `legacy-transformers`. The launcher below uses the image's bundled environments by default, matching the
split and caption workflow.

Define the launcher once. It mounts the workspace at `/config`, recordings read-only at `/data/recordings`, and
writable output at `/data/curated`:

```bash
curator_launch() {
  pixi run -e dev cosmos-curator local launch \
    --image-name cosmos-curator --image-tag "$CURATOR_IMAGE_TAG" --curator-path . \
    --extra-volumes "$CURATOR_RECORDINGS:/data/recordings:ro,$CURATOR_CURATED:/data/curated" \
    "$@"
}
```

For the optional slim-image setup, build with `--slim --envs default,model-download,legacy-transformers` and install
those environments in the checkout:

```bash
pixi install --frozen -e default -e model-download -e legacy-transformers
```

For this slim-image setup, replace the launcher definition with the following version. It mounts the local
environments through `--pixi-path .` for every command below, so the remaining commands work unchanged:

```bash
curator_launch() {
  pixi run -e dev cosmos-curator local launch \
    --image-name cosmos-curator --image-tag "$CURATOR_IMAGE_TAG" --curator-path . --pixi-path . \
    --extra-volumes "$CURATOR_RECORDINGS:/data/recordings:ro,$CURATOR_CURATED:/data/curated" \
    "$@"
}
```

See [Useful Options for Local Run](../../client/end-user-guide.md#useful-options-for-local-run).

Download the caption and embedding models' weights; they land under `/config/models`:

```bash
curator_launch -- pixi run --as-is model-download --models qwen3_8_27b_fp8
curator_launch -- pixi run --as-is model-download --models cosmos_embed1_336p
```

## Publish the complete rig

```bash
curator_launch -- pixi run --as-is -e default python -m cosmos_curator.next.recipes.multimodal_split.pipeline \
  /config/multimodal-multicamera-split.yaml
```

Rerunning the same split output resumes durable session checkpoints, skips canonical completed sessions, and catches
up the episode and error catalogs. Source artifacts and the input index must remain immutable. Use a fresh output
path after changing the split contract; outputs from the earlier development format cannot be resumed.

## Inspect the split

The split prints a JSON summary and fails if its episode accounting does not balance. Check `episodes_dropped`,
`failures`, and `failures_by_category`. Read `<output.path>/errors.lance` for canonical failures by session, episode,
and sensor. Optional planning reports at `<output.path>/errors/<session_id>/span_planner.json` are diagnostic history;
interpret them alongside the current accounting and published rows.
Record actual episode counts and source exclusions.

Read the published table through the same runtime. If you changed the split output path, update the table path here
and in both result-inspection commands below:

```bash
curator_launch -- pixi run --as-is -e default python -c '
import lance

table = lance.dataset("/data/curated/full-rig/episodes.lance")
columns = ["episode_id", "camera_media", "sensor_media", "row_count", "sampling_fps"]
for row in table.to_table(columns=columns).to_pylist():
    print(row["episode_id"],
          [camera["camera_key"] for camera in row["camera_media"]],
          [sensor["sensor_key"] for sensor in row["sensor_media"]],
          row["row_count"], row["sampling_fps"])
    for camera in row["camera_media"]:
        print(camera["media_location"])
'
```

Every published row must contain exactly your configured cameras and Ego source, with recorded hashes and valid
frame counts/rates. Decode representative published MP4s before captioning or embedding. Set `CURATOR_CAMERA_CLIP`
to one of the printed media locations, then repeat for other representative views:

```bash
CURATOR_CAMERA_CLIP='/data/curated/full-rig/sessions/.../front_wide.mp4'
curator_launch -- pixi run --as-is -e default ffmpeg -v error -i "$CURATOR_CAMERA_CLIP" -f null -
```

## Caption three selections

All three caption configs use the same episode table:

| Example | Camera | Context | Prompt | Effective result key |
| --- | --- | --- | --- | --- |
| [Front](../../../examples/multimodal-multicamera-front-caption.yaml) | `front_wide` | `video_only` | default | `default_front_wide` |
| [Side](../../../examples/multimodal-multicamera-side-caption.yaml) | `left_fisheye` | `video_only` | default | `default_left_fisheye` |
| [Rear](../../../examples/multimodal-multicamera-rear-ego-caption.yaml) | `rear_fisheye` | `ego_trajectory_summary` | custom | `rear_view_custom_v2_rear_fisheye` |

Each uses `qwen3_8_27b_fp8`, `tag_camera_key: true`, and `execution.inference_batch_size: 4`. High-resolution video
can exhaust host memory at the recipe default batch size of 32; 4 is a conservative starting setting. Tune down if
needed for your memory budget. Execution tuning does not change caption identity.

The rear example's custom prompt identifies objects as behind the vehicle and uses image-relative positions. It asks
for any supported Ego distance or speed in a separate sentence, without inferring forward or reverse travel from the
rear images. Ego describes motion of the vehicle carrying the camera; it supplies neither camera extrinsics nor a
mapping of Ego axes to image directions.

```bash
curator_launch -- pixi run --as-is -e default python -m cosmos_curator.next.recipes.multimodal_caption.pipeline \
  /config/multimodal-multicamera-front-caption.yaml
curator_launch -- pixi run --as-is -e default python -m cosmos_curator.next.recipes.multimodal_caption.pipeline \
  /config/multimodal-multicamera-side-caption.yaml
curator_launch -- pixi run --as-is -e default python -m cosmos_curator.next.recipes.multimodal_caption.pipeline \
  /config/multimodal-multicamera-rear-ego-caption.yaml
```

## Inspect captions and recover

When upgrading, stop the legacy writer for the selected caption pair and follow the
[cutover and recovery contract](../design/multimodal-av-captioning.md#result-contract), including the config and
JSON summary changes.

Compatibility with the current caption result-field contract is targeted for retirement in the first release after
January 31, 2027. Existing columns will remain readable; further caption enrichment after that cutover will require
fresh result pairs. See the [planned retirement notice](../design/multimodal-av-captioning.md#result-contract).

The three example commands process all pending fragments by default and print a JSON summary. Inspect `errors`
and `cleanup_complete` after each run. If you set `execution.max_fragments` to bound a run, rerun the same command
while `remaining_fragments > 0`. This count covers the input snapshot pinned for that run. If the episode producer
appends during captioning, run again after those appends are visible, even if the previous run reported zero.

Read caption metadata through the runtime:

```bash
curator_launch -- pixi run --as-is -e default python -c '
import lance

table = lance.dataset("/data/curated/full-rig/episodes.lance")
rows = table.to_table().to_pylist()
for row in rows:
    print(row["episode_id"])
    for name, metadata in row.items():
        if name.startswith("caption_") and name.endswith("_metadata") and metadata is not None:
            print(name, metadata["status"], metadata["camera_key"],
                  metadata["result_key"], metadata["media_sha256"])
'
```

Inspect the three results' statuses and selected-camera media hashes against their episode descriptors. Each result
also binds the episode's materialization digest. Rear metadata records the exact prompt template in `prompt`,
together with `ego_media_sha256`, `decoder_mapping_digest`, and `context_digest`.

Inspect rear captions against sampled rear frames for unsupported ahead/forward claims about objects behind the
vehicle. A custom prompt is guidance, not a guarantee of viewpoint or general caption accuracy.

Rerunning the same config resumes interrupted work and skips valid terminal results, including `success`, `error`,
and `truncated`; it does not retry them. To recompute, choose a fresh base `output.result_key`, such as `run2`.
This creates new caption and metadata columns for all episodes in the table and preserves earlier results.

## Embed selected cameras together

The [embedding example](../../../examples/multimodal-multicamera-embedding.yaml) uses the same episode table and
selects `front_wide` and `left_fisheye` in one run. After validating the config and staging Cosmos-Embed1 weights in the
setup above, run:

```bash
curator_launch -- pixi run --as-is -e default python -m cosmos_curator.next.recipes.multimodal_embedding.pipeline \
  /config/multimodal-multicamera-embedding.yaml
```

Use `video.camera_keys: all` to select every view; this is also the default when `video` is omitted or empty.
The example's `output.result_key: default` resolves to `default_front_wide` and `default_left_fisheye`, following the
caption camera-tagging rule. Each camera receives a separate 768-dimensional float32 vector and metadata sibling,
for example `embedding_video_default_front_wide_ce1_336p_v1`. The model represents each camera independently.
All selected pending camera results become visible in one Lance result commit, preserving existing caption columns.

## Inspect embeddings and recover

Read the embedding vectors and metadata through the same runtime:

```bash
curator_launch -- pixi run --as-is -e default python -c '
import lance
import numpy as np

dataset = lance.dataset("/data/curated/full-rig/episodes.lance")
fields = [name for name in dataset.schema.names
          if name.startswith("embedding_video_") and not name.endswith("_metadata")]
columns = ["episode_id", "materialization_digest", "camera_media"]
columns += [name for field in fields for name in (field, field + "_metadata")]
for batch in dataset.scanner(columns=columns).to_batches():
    for row in batch.to_pylist():
        cameras = {camera["camera_key"]: camera for camera in row["camera_media"]}
        for field in fields:
            vector, metadata = row[field], row[field + "_metadata"]
            if metadata is None:
                print(row["episode_id"], field, "pending")
                continue
            camera = cameras[metadata["camera_key"]]
            binding_matches = (
                metadata["episode_id"] == row["episode_id"]
                and metadata["materialization_digest"] == row["materialization_digest"]
                and metadata["media_sha256"] == camera["media_sha256"]
            )
            dimension = len(vector) if vector is not None else None
            norm = float(np.linalg.norm(vector)) if vector is not None else None
            print(row["episode_id"], field, metadata["status"], metadata["camera_key"],
                  metadata["error_code"], dimension, norm, "binding_matches=", binding_matches,
                  "episode_duration_ns=", metadata["episode_duration_ns"],
                  "media_duration_ns=", metadata["media_duration_ns"])
'
```

For the example's 336p model, a successful result has 768 finite float32 values with norm within 0.02 of one.
The Lance vector field is a nullable fixed-size list; `error` and `unsupported_duration` rows have a null vector and
terminal metadata. Two null fields mean pending work. Check every published result's camera, episode, materialization,
and media-hash binding, then inspect error codes and recorded episode/media durations when a vector is absent.
This checks stored results and provenance; retrieval quality still needs relevant queries and examples.

Inspect the run summary's `cameras` entries for actual field names, terminal counts, and error codes. Interrupted runs
reuse episode/camera checkpoints. Adding a camera skips compatible results already published; unchanged reruns perform
no inference or result commit. Published errors remain terminal; recomputation requires a new base result key.
See the [embedding design](../design/multimodal-av-video-embedding.md) for duration eligibility, publication backend
requirements, and recovery limits.
