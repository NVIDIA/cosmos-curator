# Curator Next: Video Task Annotation

`video-task-annotate` defines an annotation for each standalone clip produced by
[video-transcode](curator-next-video-transcode.md). One Qwen3-VL-32B request
samples the whole clip and answers both the task and defect questions. Each
clip gets one result regardless of duration; no window-level answers are
combined. Its logical identity is the existing `clip_id`, not the media path
or a frame window. The recipe reads the transcoded media and publishes its
annotation fields back to the clip table through shared enrichment.

## Run locations

The [run config](../../../cosmos_curator/next/recipes/video_task_annotate/config.py)
derives the clip table and staging root from the media root when left unset.
For an existing table such as `s3://example-bucket/tables/clips.lance`, put the full URI in
`input.clips_lance_uri`. Keep `input.media_root` set to the directory containing `clips/`.
The clip table, staging root, and `<media_root>/clips` must not overlap.
Validation compares location strings at directory boundaries after resolving local symlinks, `<media_root>/clips`
included, so a sibling such as `<media_root>/clips2` does not overlap `<media_root>/clips`. An alias that resolving
symlinks cannot reveal, such as a bind mount or a different letter case on a case-insensitive filesystem, passes
validation. S3 locations are compared as strings.
Set the run config's `schema_version` to the integer `1`.

## Stored annotation

The recipe owns the `task_annotation` enrichment field set on the clip table.
All six top-level fields are nullable while the clip is pending:

| Column | Arrow type | Meaning |
| --- | --- | --- |
| `task_name` | string | Task name, requested in snake_case (for example `cleaning_trays`) |
| `task_description` | large string | One-sentence task summary |
| `subtask_name` | string | Three to five sentences summarizing the steps in order |
| `body_type_category` | string | `body`, `hand_only`, or `other` |
| `defect_answers` | struct | One nullable bool per configured question ID in question order |
| `task_annotation_metadata` | struct | Status, provenance, token counts, and error details |

Metadata has five required members on a terminal row: `task_annotation_schema_version`
(int32), `contract_digest`, `status`, `model_id`, and `model_revision` (strings).
The nullable `input_token_count` and `output_token_count` are non-negative int64
counts, not booleans. An output count at `max_output_tokens` makes reaching that
limit visible without adding a third status. `error_type` is a nullable string
and `error_message` a nullable large string.

- `success`: Parsed response with a category and a non-null `defect_answers`
  struct. A null answer means no usable yes-or-no answer. Any of the three texts
  may be null; the metadata error fields must be null.
- `error`: A terminal media download fault or any exception while converting one
  reply into an annotation keeps the clip's `clip_id` but leaves the category,
  answers, and all three texts null. Metadata holds a non-empty type and message,
  such as `ResponseParseError` for invalid or excessively nested JSON. Retryable,
  media preparation, and engine failures do not produce terminal per-clip rows.

## Result identity and reruns

The result contract hashes a canonical JSON description of the schema version,
model key, repository ID, revision and precision, prompt and parser versions,
ordered questions (ID, answer key, wording), the request shape and chat-template
arguments, the video settings (including `do_sample_frames`), generation settings,
field types, token-count rules, and terminal states. The model is `qwen3_vl_32b` in BF16, at the
revision pinned in [`all_models.json`](../../../cosmos_curator/configs/all_models.json).
Input and staging locations and execution settings, including parallelism, do not
enter the digest. It is not a fingerprint of the input media or a guarantee of
deterministic generation.

The configurable defect questions are separate from the fixed category and
task-text questions in [the prompt](../../../cosmos_curator/next/recipes/video_task_annotate/prompt.py).
[The parser](../../../cosmos_curator/next/recipes/video_task_annotate/parser.py)
owns response normalization and the body category vocabulary.

One result version is allowed per table. Other recipes can encode a variant
and version in a field name (for example, `caption_<variant>_v1`); here fixed
names let selection and text readers use a standard projection. Field
registration alone cannot distinguish contracts with the same shape. Terminal
validation requires each row's digest, schema version, model ID, and model
revision to match the selected contract. When changing the result contract, use
Lance `drop_columns` on the entire field set and rerun annotation for the whole
table if the existing fields all belong to this annotation field set. Shared
enrichment registration diagnoses collisions with fields outside the set.
A selection-criteria change does not change the annotation or require a rerun.

## Selection

Choose question IDs once against the table's configured set. An unknown
criterion ID is an error. For each row:

1. An error row or a row without a `defect_answers` mapping is `undetermined`.
2. Any configured reject criterion answered `true` gives `reject`, even if
   text is missing. A `false` or null answer does not trigger.
3. A null `task_name` or `subtask_name` gives `undetermined`. `task_description`
   does not participate.
4. Otherwise the verdict is `keep`.

The `default` criteria use 15 of the 16 default questions, excluding
`little_scene_dynamics`. `no_filter_post_production_text` additionally omits
`post_production_text`, leaving 14 criteria.

A selection feeding the existing text readers must project only `keep` rows. Curation's
[`canonicalize_labels`](../../../cosmos_curator/next/recipes/curation/fairness.py)
raises on a null `task_name`. Embeddings' staging function
[`attach_row_identity`](../../../cosmos_curator/next/recipes/embeddings/staged.py)
casts to a projection of
[`EMBED_SOURCE_ROW`](../../../cosmos_curator/next/embeddings/schemas.py),
whose `task_name` and `subtask_name` are non-null. Null fails the cast; an empty
string instead passes staging and can yield a content-free embedding. The
annotation parser normalizes empty model text to null.

### Example rows

Illustrative rows under `default`; the defect column shows just `slideshow`,
with all other answers `false` on successful rows. The verdict is shown for
explanation only. The error row carries a message such as `Model response must be a JSON object, got list`.

| `clip_id` | `task_name` | `task_description` | `subtask_name` | Category | `slideshow` | Terminal status | Derived verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `example-1` | `assembling_parts` | The person aligns and fastens two pieces. | The person picks up two pieces. They align the edges. They fasten them together. | `hand_only` | `false` | `success` | `keep` |
| `example-2` | null | null | null | `other` | `true` | `success` | `reject` |
| `example-3` | `assembling_parts` | null | null | `body` | `false` | `success` | `undetermined` |
| `example-4` | null | null | null | null | null (struct is null) | `error`: `ResponseParseError` | `undetermined` |

## Request, frame selection, and generation

The [request hook](../../../cosmos_curator/next/recipes/video_task_annotate/request.py)
sends one `user` message with a `video/mp4` data URL followed by the annotation
prompt as text, with no system message or chat-template overrides. The request
contract specifies one video per prompt and multimodal preparation with the
`string` content format. The request sets `do_sample_frames: false` so the model
processor does not sample the frames again after the video loader selects them.
A download error marks the row to bypass inference and carries no token counts.
An exception while converting one reply into an annotation becomes that clip's
error row and retains the engine's token counts. If the exception message is
empty, the error row records the exception type as its message. The warning logs
the clip ID, exception type and message, and token counts without attaching the
exception, so traceback frame locals are not included.

With the `video` section omitted, the recipe sets and digests its JSON schema
defaults: 2 fps, 4 to 768 frames, whole-video pixel bounds of 4,096 to
25,165,824, and `max_video_tokens: 768`. The value 768 is the per-frame budget qwen-vl-utils
applies; setting it also passes `cap_pixels_per_frame: true`, without which
the pinned Transformers releases leave the cap off. On Qwen3-VL, the only
model this recipe selects, the budget is a per-frame ceiling.
The per-frame budget interacts with the whole-video budget and minimum size;
it does not prescribe a fixed frame resolution. Actual runtime frame sizes are
unverified until a GPU run.

A `video` section overrides only the fields it names; the others keep the
recipe defaults. Set `fps`, `min_frames` and `max_frames` all to null to
delegate temporal sampling to the backend, or both pixel bounds to null to
delegate the pixel bounds; a group that is only partly null is refused. A null
`max_video_tokens` turns the cap off. The contract records the exact emitted
`media_io_kwargs` and `mm_processor_kwargs`, not the backend's unconfigured
defaults.

Generation defaults are `temperature: 0.1`, `top_p: 0.001`,
`repetition_penalty: 1.05`, `max_output_tokens: 512`, and
`max_model_len: 32768`. `top_k: 0`, `min_p: 0.0`, and
`presence_penalty: 0.0` leave those controls inactive. `temperature` accepts
values from 0 to 2 inclusive; `top_k` accepts nonnegative integers, with 0
the only spelling for no limit. The output limit must be smaller than the
context limit. All generation settings are configurable and enter the digest.

## Execution and recovery

Enrichment reads pending clips. The plan repartitions them into fixed blocks
of `execution.rows_per_media_task` rows, then downloads each block's clips in
turn through the shared [`MediaFetch`](ray-data.md#large-source-downloads-and-curator_io)
pool. The shared vLLM transform runs the
requests, and the recipe converts outputs to terminal rows. Checkpointed writes
stage the rows for one atomic publication. See
[checkpoint recovery](curator-next-checkpoint-recovery.md) for selection, resume,
and publication rules.

An object-level download failure (`MediaObjectError`), including a size
mismatch or exceeding the recorded clip size, becomes a terminal error row.
Any exception while converting one reply into an annotation also becomes a
terminal error row. This includes parse errors from invalid or excessively
nested JSON, exceptions caused by conversion code defects, and `MemoryError`.
A decode failure in multimodal preparation aborts the run, and so does a per-request engine failure
because the [shared transform](../../../cosmos_curator/next/inference/vllm.py)
sets `should_continue_on_error=False`. If the cause is unchanged, a rerun fails again.
Systemic media failures (`MediaSystemicError`), exhausted transport retries,
and engine or actor failures that Ray cannot recover from propagate; the next
run resumes from checkpoints.

Each engine replica uses `execution.tensor_parallel_size` GPUs. The CPU pools
for media preparation, chat templating and tokenization start at one actor
each and can grow to the engine pool's ceiling, independent of the number of
engine replicas started on the available GPUs. Lower
`execution.max_concurrent_batches` to limit concurrent Ray actor calls per
engine replica and reduce engine-stage host memory. That setting does not change
the CPU-stage reservations. Lower `execution.inference_batch_size` to reduce
the decoded media reserved per CPU worker by holding fewer clips per batch.
The fixed per-worker overhead does not change.

Reservations use `execution.source_frame_pixels` (default: 1920 by 1080 pixels).
Sizing uses the lower of `video.max_frames` and the Qwen3-VL loader cap of 768 frames, or
768 when sampling is delegated. Clips with fewer pixels or decoded frames
can leave some reserved memory unused. A clip with more pixels per frame
can exceed the reservation and exhaust the worker's host memory.

With tensor parallelism enabled, the recipe sets `VLLM_ALLREDUCE_USE_FLASHINFER=0`
and `fuse_allreduce_rms=False`. This disables the default FlashInfer
all-reduce path and the fusion path that can independently select its MNNVL
backend during single-node warmup. A one-GPU replica needs neither override.
