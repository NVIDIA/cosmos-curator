# Curator Next Clip Scores

Run `clip-scores` after video-transcode to add raw scores to its existing Lance clip table. The recipe does not decide
whether a clip passes a threshold. It uses the same [frame-filter plugins](curator-next-filters.md) as source filtering,
but its inputs are the **encoded clips**, not the original source.

## Run locally

`cosmos-curator pipeline template clip-scores` prints the recommended preset, aesthetic and motion on the encoded
clips. Edit `input.media_root`:

```yaml
schema_version: 1
kind: clip-scores
input:
  media_root: /data/video-transcode
scorers:
  - kind: aesthetic
    name: aesthetic
  - kind: motion
    name: motion
```

`input.media_root` is the video-transcode media root. `input.clips_lance_uri` defaults to `<media_root>/lance` and
`output.staging_root_uri` to `<media_root>/staging/clip-scores`; set either to override it.
Run `pixi run --as-is run-pipeline clip-scores.yaml --json` in the runtime environment. The table and staging root
must be accessible to the Ray workers.

- **Aesthetic** samples at a fixed 1 fps and records the minimum frame score. It requires CUDA actors in the
  `default` runtime with the `clip_vit` and `aesthetic_scorer` model weights staged.
- **Motion** runs on CPU in the same decode and checks every display frame.
  A clip containing a B picture is `not_measurable`. With B-frames enabled, libx264 can still write a short or
  fast-moving clip with no B pictures. Motion scores that clip even though x264 uses several reference frames, with
  an error that depends on the content; see the [motion domain](curator-next-filters.md#motion-cpu-frame-filter).
  Keep the video-transcode `video_encoder` at its default, `libopenh264`, for tables you score for motion.
- Each scorer writes one column, here `clip_score_aesthetic` and `clip_score_motion`. Its `status` is `ok`,
  `not_measurable` (for example, motion on a clip outside its domain), or `media_error`;
  [Read the result](#read-the-result) defines each field and status.
- Thresholds are applied downstream. Configuration validation refuses a decision threshold on a clip scorer:
  `max_score` for blockiness, `min_score` for motion, or `min_ratio` for object presence, which still requires its
  per-detection `min_score`.
- Blockiness is optional: add an entry with `kind: blockiness`, a name, and a `sample_fps` before the first run, or
  later as described in [Rerun and add scorers](#rerun-and-add-scorers). A configuration whose scorers all run on
  CPU allocates no GPU actors.

## Read the result

The work ID is the globally unique, non-null `clip_id`, which identifies one transcode rendition of a span. The recipe
reads `clip_uri` and `clip_duration_ns` from the pinned Lance snapshot. It does not read or write the source's
`filter_results`. Each configured name creates one nullable struct column, `clip_score_<name>`. Its children are
`score` (double), `status`, `contract_id`, and `error_type` (strings). `contract_id` identifies the scorer settings,
including sampling and the host's scoring contract version. Clip locations, durations, and the referenced bytes must
remain immutable for that rendition.

Here are projected example rows for a scorer named `blockiness`. The values `clip-a` and `score-config` abbreviate
digests:

```json
{"span_id":"span-a","clip_id":"clip-a","clip_uri":"/data/clips/clip-a.mp4","transcode_error_type":null,"clip_score_blockiness":{"score":0.125,"status":"ok","contract_id":"score-config","error_type":null}}
{"span_id":"span-b","clip_id":null,"clip_uri":null,"transcode_error_type":"no_frames","clip_score_blockiness":null}
{"span_id":"span-c","clip_id":null,"clip_uri":null,"transcode_error_type":null,"clip_score_blockiness":null}
{"span_id":null,"clip_id":null,"clip_uri":null,"transcode_error_type":null,"clip_score_blockiness":null}
```

- **Successful transcode:** The worker stages or borrows the clip, indexes packets without decoding, and decodes video
  once per processing attempt. One decode task computes CPU scores and prepares frames for the shared GPU filter
  stage. Transient frame and result columns never become Lance fields. With GPU scoring enabled, each CPU decode task
  requests 2 GiB of Ray worker memory plus the GPU scorers' prepared-frame payload bounds for one clip, sized from
  `execution.decode_memory_max_duration_s` (a reservation cap, not a scan of the table and not a rejection gate).
  Earlier clips' prepared frames wait in the
  task's output buffer only up to Ray's target block size, which the 2 GiB covers.
  This is a separate decode from the upstream transcode.
- **Terminal transcode failure:** A span whose transcode recorded a terminal error has no clip, so its `clip_id` is
  null and it is outside the recipe's work set: its score groups stay null and no media is opened. Read
  `transcode_error_type` to tell it from an unscored clip. Only a transcode that records a span it cannot encode as a
  terminal row produces this outcome; a transcode that raises on such a span leaves it pending instead.
- **Pending transcode:** A real span with neither a clip nor a terminal transcode error makes the recipe stop before
  processing, through video-transcode's shared readiness check. No score result is written for any row by that
  invocation. Finish transcode and rerun. Nullable score columns can already be present because shared enrichment
  registers them in a separate schema commit.
- **Source outcome:** A null `span_id` has no clip either; it never acquires a clip score.

A confirmed media fault becomes `media_error` with a null score and `error_type` of `media_object` or `invalid_media`
in every configured group. An encoded clip with no video stream is `invalid_media`. Transport failures after
`execution.media_attempts` reads and Ray's task retries, permissions failures, unexpected indexing or decoder errors,
and plugin failures that do not establish a media fault stop processing and are not stamped as terminal.
The shared summary's `errors` counts terminal rows once, regardless
of how many scorers were configured; the group carries the reason. A clip that decodes but in which a scorer
measured nothing, such as [`motion`](curator-next-filters.md#motion-cpu-frame-filter) on a clip outside its domain or
without eligible motion vectors, gets `not_measurable` with a null score and a null `error_type` in that scorer's
group only; the other groups keep their scores, and the row is not counted in `errors`. `processed_rows` counts rows
staged by this invocation, not physical source outcomes, failed transcodes, or previous results.

`execution.rows_per_media_task` sets the number of clips per decode task, with a final task that may contain fewer.
Size it by the [media task rule](curator-next-checkpoint-recovery.md#enrichment-contract).
On the GPU path, each decode task still prepares one clip at a time.
The plan sets the [operator resource reservation ratio](ray-data.md#operator-resource-reservations) to zero on its own
context so decoding can use the CPUs the light checkpoint steps would otherwise hold.
The GPU scoring actor requests a quarter CPU because Ray defaults to one OpenMP thread for requests below two CPUs,
so the fraction leaves the actor's thread count unchanged and frees scheduler CPUs for decoding.
Each worker process that reads clips logs a cumulative INFO summary at most once per minute of recorded work: calls,
rows, wall time, delivered MiB, transport time, delivered reads, read attempts, and time spent on attempts and backoff
that delivered no bytes. A worker that has made no remote reads, as with local clips, logs only calls, rows, and wall
time. A call is one CPU scoring batch or, on the GPU path, one clip's preparation, whose wall time excludes GPU scoring.
The figures help distinguish remote storage time from the rest of the call; the worker's last partial minute is not
logged.

## Rerun and add scorers

Publication is a [shared enrichment](curator-next-checkpoint-recovery.md#enrichment-publication) update to the
configured score fields, not an append or replacement of span rows. Provide one writer per field set and workspace.
Readers may see nullable fields after registration; all results in a selected set of whole fragments become visible
together in one Lance commit. The working table and staging root must not be reused for a different table, and the
config refuses a table, staging root or `<media_root>/clips` that is, lies inside, or contains another of the three.

- Start with A and B together on a fresh table to share the clip decode. Rerun that same set with the same scorer
  settings to pick up remaining fragments or skip completed work without decoding again.
- To add B after A has run, configure **only B** under a new name. It gets its own field set and decodes the clip
  again; A's result is not rewritten. Switching from A to A+B is not a supported migration: overlapping sets do
  not own the same fields.
- A changed scorer cannot reuse or overwrite completed results under its old name. Use a new name in a separate
  run, or start with a fresh scored table. A score belongs to its `clip_id`, which names one transcode rendition, so
  it is never reused for another rendition.

## Source scores, clip scores, and scope

The placement of the plugin determines its inputs. `source_filters` runs only in the PyAV TransNetV2 cutting path.
It evaluates the source and can reject it; in score-only mode the source measurement is copied to its span rows.
It forms part of the cut contract, so a change requires another cut. `clip-scores` evaluates the encoded clip and
requires no re-cut. There is no pre-transcode per-span host. Thresholds and the ordering of more expensive scorers
are downstream decisions. Cluster qualification is separate from this scoring contract.
