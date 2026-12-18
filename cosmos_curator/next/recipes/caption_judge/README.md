# Curator Next `caption-judge`

Compare two captions against the candidate clip's MP4 and publish one judgment per `clip_id` to Lance.
Finish both caption runs before judging. Published IDs are skipped on subsequent runs, including those with
missing partners or terminal errors.

## Quick start

Configure an OpenAI-compatible multimodal endpoint in `~/.config/cosmos_curator/config.yaml` or the file named by
`COSMOS_CURATOR_CONFIG_FILE`. Make the profile available to the driver and workers.

```yaml
endpoints:
  default:
    base_url: "https://endpoint.example.com/v1"
    api_key: "example-api-key"
```

Generate a config, edit its inputs, judge model, and output root, then preview and judge up to ten pending clips.

```bash
cosmos-curator pipeline template caption-judge > caption-judge.yaml
cosmos-curator pipeline render caption-judge.yaml --set execution.max_items=10
cosmos-curator local launch --curator-path . -- \
  pixi run --as-is run-pipeline caption-judge.yaml --set execution.max_items=10 --json
```

Omit `input.candidate.clips_lance_uri` to compare columns in the baseline table. Set it to compare two tables
by `clip_id`. Both tables must use the same IDs for the same clips.

## Inputs and selection

- Each side supplies a `caption_field` and may specify a companion `metadata_field`. Discovery uses
  `<caption_field>_metadata` when available. For fields owned by `video-caption`, that companion is required.
  If any non-null ID still has null companion metadata on either side, discovery stops before saving a selection.
  Finish `video-caption` and rerun the judge.
- Discovery scans IDs on pinned Lance versions. It skips null IDs and rejects empty strings before saving a
  selection. It excludes published IDs and applies `execution.max_items` in `clip_id` order before loading the
  selected captions in batches. The driver holds the ID index and the selected Arrow rows. A resumed attempt
  reuses its saved selection.
- Keep each clip's captions and MP4 immutable across attempts. For two tables, wait for both sets of IDs to be
  complete. Discovery checks canonical `video-transcode` tables for pending spans before matching IDs. Terminal
  transcode errors do not block discovery. A clip found on only one side gets a permanent `not_comparable` row.

## Judging and results

Only differing, non-empty pairs with usable inputs need media and inference. The `curator_io` pool fetches the
candidate's `clip_uri`, checking `clip_size_bytes` when present. CPU actors send the full MP4 as a `video_url` data URL
to `/chat/completions`. Set `judge.model` to an explicit model served by the configured endpoint; sampling defaults to
medium reasoning effort and 8,192 output tokens. The default `deterministic_swap` order hashes `clip_id` to assign
Caption A and Caption B, then maps the
verdict back to the original sides.

The canonical table at `output.judgments_lance_uri` (default `<output_root>/lance`) stores both captions, provenance,
token counts, the verdict or error details, and `judgment_schema_version = 1`.

| Status | Meaning |
| --- | --- |
| `judged` | One JSON verdict with winner, numeric confidence in [0, 1], reason and per-side errors. The winner is `baseline`, `candidate` or `tie`. |
| `unchanged` | The captions are identical and non-blank. |
| `not_comparable` | Duplicate or unmatched ID, missing or blank caption, missing candidate URI or invalid size. |
| `input_terminal_error` | Caption metadata reports an error on either side. |
| `media_error` | The clip has a terminal media object error. |
| `judge_failed` | HTTP 413, content filtering or refusal. |
| `judge_invalid_response` | Invalid verdict (including duplicate JSON keys) or empty output at the token limit. The row keeps a bounded `raw_judge_response`. |

The CLI winner totals and JSON `status_counts` and `winner_counts` cover the **entire judgment table**.
Use `selected_items`, `appended_rows` and `errors` for the current run.

## Failure and recovery

Run **one producer at a time** per judgment table and staging workspace. The caller enforces this.
Keep `output.staging_root_uri` (default `<output_root>/staging/caption-judge`) available across retries.
[Shared append publication](../../../../docs/curator/design/curator-next-checkpoint-recovery.md#append-publication)
makes a selection visible in one atomic Lance commit. Execution is at least once. An HTTP call that succeeded
can be repeated if another item fails or a worker is lost before the batch results are durably checkpointed.

- HTTP 408, 429 and 5xx, transport errors, timeouts and malformed response envelopes retry up to
  `execution.max_request_attempts`. Exhaustion fails the phase.
- HTTP 400 and 422 can indicate a model or sampling configuration problem affecting every clip. They fail the
  phase immediately, as do redirects, authentication errors and other unexpected HTTP statuses. Fix the endpoint
  and resume with the same output if the result contract is unchanged.
- `execution.max_concurrent_requests` bounds simultaneous encoding and requests per judge actor.
  `execution.no_progress_timeout_s` defaults to at least 30 minutes and accounts for a full judge batch with retries
  and backoff. Override it for deployments that need a different Ray Data stall timeout.
- Exceeding `execution.media_max_bytes` (default 100 MiB) stops processing so you can raise the limit and resume.
  Check the endpoint's inline request size limit first. An HTTP 413 is terminal for that clip.
- Rendered configs and Ray actor arguments include `execution.endpoint_profile` and execution tuning. The driver
  validates the profile and each judge actor resolves its URL and credentials locally. The URL and key stay out of
  rendered configs and actor arguments. Execution settings and credentials are excluded from the result contract
  digest and Lance metadata.
- Use a fresh output root for incompatible result contracts. Changing input locations or fields, model, prompt,
  presentation order or sampling settings changes the contract.

CPU tests exercise recovery on a fresh local Ray cluster. Managed Slurm worker churn and head loss are unqualified.
