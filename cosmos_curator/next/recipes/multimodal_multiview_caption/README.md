# Multi-view episode captioning

Use this recipe when one caption must combine synchronized camera views from indexed episodes produced by
[`multimodal-split`](../multimodal_split/README.md). For one selected camera, with or without Ego context, start with
[`multimodal-caption`](../multimodal_caption/README.md).

The supported configuration is `video_only` with `qwen3_8_27b_fp8`. See the
[validated profile and limits](#validated-profile-and-limits) for the exercised profile and qualification limits.
For transcoded clip tables, use [`video-caption`](../../../../docs/curator/design/curator-next-video-captioning.md).

## Prepare and run

Inputs require record schema 6, media contract 10 and Lance storage format 2.2. Media and standalone indexes must
remain immutable and accessible to workers. Each selected view must have source-established timing on the episode
clock, directly or through an explicit measured mapping. Reset playback timestamps do not establish synchronization.

Run with the prepared `default` runtime and staged model weights under `/config/models/<model_id>` on inference workers.
CPU preparation workers also need compatible runtime libraries and local processor/tokenizer/config assets at that
model path; preparation loads no model weights. Workers do not download assets.

Start from the [three-camera example](../../../../examples/multimodal-multicamera-multiview-caption.yaml), which uses
keys from the [split example](../../../../examples/multimodal-multicamera-split.yaml):

```bash
cosmos-curator pipeline template multimodal-multiview-caption > joint-caption.yaml
# Edit the input location and exact camera keys, then validate.
cosmos-curator pipeline validate joint-caption.yaml
pixi run --as-is -e default run-pipeline joint-caption.yaml
```

The template sets `execution.max_fragments: 1`, which limits fragments, not episodes. Rerun until
`remaining_fragments` is `0`, or remove the cap before starting a new selection; changing it does not affect a selection
already in progress. Use `cosmos-curator pipeline schema multimodal-multiview-caption` to see all settings.

The standalone template has its own camera list and valid batch defaults. `schema`, `template`, `validate` and
`render` use the same configuration model.

## Configuration

| Setting | Contract |
|---|---|
| `kind` | `multimodal-multiview-caption` |
| `context.variant` | Defaults to `video_only`; unsupported explicit values are rejected |
| `context.cameras` | At least two unique exact camera keys, in delivery order |
| Camera `label` | Optional model-visible text; defaults to the exact key |
| Camera `clock_mapping` | Optional name in `clock_mappings`, mapping the source clock to the episode clock |
| `context.camera_max_delta_s` | Inclusive nearest-observation tolerance, default 0.05 seconds; earlier-frame ties |
| `inference.prompt.mode` | Required `default` or `custom` |
| Custom `template` | Exact final instruction after YAML parsing; nonblank, no `{ego_trajectory_context}` sentinel; other braces are literal |
| `output.result_key` | Joint result namespace, default `default`; custom prompts require a key not starting with `default` |
| `output.staging_root_uri` | Defaults to `staging/multimodal-multiview-caption` beside the episode table |
| `execution.media_batch_size` | Episodes prepared sequentially per task; default 1 |
| `execution.inference_batch_size` | Episodes per inference batch; default 1 |
| `execution.max_concurrent_batches` | Calls in flight per model replica; default 1 |
| `execution.media_concurrency` | Preparation tasks; default 1, with positive-integer or `auto` overrides |

`context.camera_key` and `output.tag_camera_key` are not settings of this recipe. Resource placement, concurrency,
parallelism, retries and batch sizes are execution tuning. Preparation defaults to one task; `auto` remains opt-in
while scheduling is evaluated. The example also caps inference concurrency at one. Defaults are starting settings,
not a capacity guarantee.

The request contains shared-time text, then each camera header and its separate video in configured order, then the
caption instruction. Metadata `prompt` stores the resolved final instruction. The fixed preamble and header formats
participate separately in identity. Videos cover the same half-open episode-relative interval; they are not consecutive
segments. Labels do not supply camera extrinsics or establish image directions.

## Preparation and admission

Model-neutral indexed preparation validates exact media/index bindings, clock conversion and observations, then
samples a common episode grid. The ordered iterator opens one source MP4/decoder at a time. Consumers copy retained
pixels before advancing. The recipe uses the same source preparation as single-camera/Ego captioning.

The adapter samples at 2 Hz, shrinks frames on a 32-pixel grid under an area budget of 832 × 1472, and encodes separate
H.264 videos. It disables subsequent processor resizing and frame resampling. Native temporal padding uses multiples
of two frames. Exact staged-processor accounting includes all text and views before encoding, reserving 2,048 output
tokens within a 65,536-token context. The request RGB bound is 390,070,272 bytes, including temporal padding; it does
not bound native codec allocations, processor buffers, Ray copies or total worker RAM. Prepared and available engine
input counts are retained separately; disagreement logs a warning rather than failing the item.

## Results, failures and recovery

Each episode receives a nullable caption/metadata pair:

```text
caption_video_only_<result_key>_<model_key>_views_v1
caption_video_only_<result_key>_<model_key>_views_v1_metadata
```

Metadata retains schema version, result key, `video_only` context, contract digest, episode/materialization identity,
model identity/revision/precision, final instruction, status, prepared/prompt/generated token counts and error details.
The non-null ordered `views` list has non-null camera keys/labels, nullable media/index hashes, sample/effective-frame
counts and maximum residuals. Known hashes survive errors; missing descriptors have null hashes. Preparation diagnostics
remain null until that view completes.

Success/truncation requires complete view evidence and a prepared token count. Empty or whitespace-only generated
strings remain terminal captions. Available generated-token counts determine truncation at the adapter output limit.
Errors have a null caption, nonempty `error_type`, `error_message` and `failed_stage`, and null inference token counts.
Known preparation counts remain. Currently emitted stages are `selection`, `media`, `index`, `alignment`, `decode` and
`input_budget`; validation requires a nonempty stage without an allowlist. `failed_camera` identifies the first missing
or currently prepared camera. Window and request token-budget failures leave it null; accumulated RGB-budget failure
retains the current camera.

| Failure boundary | Outcome |
|---|---|
| Duplicate descriptors or no complete selected camera set in nonempty input | Preflight fails before result registration |
| Missing selected view alongside other complete episodes | Terminal episode error; no partial caption |
| Known deterministic media/index-content, alignment, shape, input-budget or corrupt/truncated source-decode failure | Terminal episode error with known ordered evidence |
| Encoder, transport/authentication, unavailable codec/processor, model/runtime or OOM failure | Attempt aborts for resume after the cause is resolved |

The index-content wrapper classifies known content exceptions and any `ValueError` raised inside its narrow scope;
storage reads outside that scope propagate. Repeatable engine input rejection recurs on unchanged reruns; resume does
not automatically skip it. Empty input performs no media or inference work.

Shared enrichment filters checkpoints before preparation and atomically publishes the pair on existing rows.
Success, truncation and terminal item errors are reusable; retrying a published error requires a new result key.
Identity binds ordered keys/labels, caption instruction and fixed request text, sampling/tolerances/clocks, model and
adapter settings, logical schema and owner. Source bindings retain episode/materialization and selected media/index
hashes. Changing result-defining inputs requires a new key. Execution tuning remains compatible with saved selections.
One active writer owns each result pair/workspace. See the [shared recovery contract](../../../../docs/curator/design/curator-next-checkpoint-recovery.md#enrichment-publication)
for immutability, checkpoint storage, receipts and publication guarantees.

Existing single-camera/Ego fields, identities and published-result reuse remain unchanged.

## Validated profile and limits

Functional GPU validation uses two real ten-second episodes with four distinct views at 2 Hz, `qwen3_8_27b_fp8` on one 96 GB
RTX PRO 6000 Blackwell GPU, TP=1/PP=1, eight CPUs, and all batch/concurrency settings one. This is a bounded functional
profile, not a minimum-memory, arbitrary-camera-count, throughput or caption-quality claim. The three-camera example
is usage guidance rather than a separately qualified GPU profile. Worker churn and cross-recorder synchronization
remain unqualified. Other models, Ego composition, tiling, hosted endpoints and other-recipe integrations are excluded.

See the [shared-boundary design note](../../../../docs/curator/design/curator-next-multiview-captioning.md) for ownership.
