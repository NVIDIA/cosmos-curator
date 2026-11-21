# `recipes/video_decide/`: typed questions about captioned clips

`video-decide` asks a fixed set of typed questions about every clip and stores the answers on the clip table. The
answers are probabilities, so selecting a dataset becomes a filter over columns:

```sql
decision_scene_v1.night > 0.8 AND decision_scene_v1.weather.choice = 'rain'
```

Each question is one of three System One types:

| Type | Answer stored | Example |
|---|---|---|
| `noul` | probability of yes, a double | `night: 0.93` |
| `choice` | `choice` and a probability per option | `weather: {choice: rain, probabilities: {clear: 0.02, rain: 0.95, ...}}` |
| `score` | expected 0-based level and a probability per level | `motion: {score: 1.4, probabilities: [0.1, 0.4, 0.5]}` |

A clip's state is its video-caption text, read by a decision model through
[vLLM's structured decisions](../../inference/decisions.py). The default model is
[`vllm-sr/d3`](https://huggingface.co/vllm-sr/d3), the Decision 3.0 model of vLLM Semantic Router. It is
Apache-2.0, built on Qwen3.8-27B, and stored as 52 GB of BF16 weights. Its probabilities are not calibrated: pick
thresholds from labeled clips, not from the raw numbers.

## Run it

```bash
pixi run --as-is model-download --models d3                        # stage the weights once
cosmos-curator pipeline template video-decide > video-decide.yaml  # set input.media_root and the questions
cosmos-curator pipeline render video-decide.yaml --set execution.max_fragments=1
pixi run --as-is run-pipeline video-decide.yaml --set execution.max_fragments=1
```

The template carries a three-question example. `cosmos-curator pipeline schema video-decide` documents every
setting.

## Contract

- **Input.** The video-transcode clip table at `input.clips_lance_uri` with one video-caption field set,
  `caption_<input.caption_variant>_v1`. Before any work starts, every clip must hold a terminal caption.
  Run video-caption on the whole table first, the same rule video-caption applies to transcodes.
- **Work item.** One clip, identified by `clip_id`. Its state is the caption text, verbatim. Captions with
  status `success` or `truncated` are answered. A clip whose caption failed gets a terminal error,
  `CaptionUnavailable`, carrying the caption's own error.
- **Outputs.** One field set per question set, named by `decisions.name`: `decision_<name>` (the answers
  struct, one field per question) and `decision_<name>_metadata` (status, contract digest, model id and
  revision, input tokens, and error type and message). Question ids and choice options are lowercase
  identifiers, because they become field names.
- **Result contract.** The question set, the pinned model, and the caption field set. Rewording a question or
  changing the model changes the results, so it needs a new `decisions.name`. A run that finds decisions made
  under another contract stops and says so. Execution settings, including `max_model_len`, are tuning.
- **Publication and recovery.** Shared enrichment: each selection is checkpointed per clip and published in
  one Lance commit, and an interrupted run resumes its saved selection. See
  [checkpoint recovery](../../../../docs/curator/design/curator-next-checkpoint-recovery.md).
- **Failures.** A read longer than `execution.max_model_len` fails the run rather than truncating the
  caption. A dead engine exits its actor, so Ray restarts it and retries its calls, with no limit on
  either. A clip that crashes the engine every time retries until nothing else moves, and then Ray Data's
  no-progress guard fails the run, 30 minutes later by default; see
  [actor pools](../../../../docs/curator/design/ray-data.md#actor-pools).

## Cost

d3 reads each question separately over the whole caption, with bidirectional attention, so nothing is shared
between a clip's questions. A clip costs about `questions × (caption + question)` prompt tokens: about 12,000
tokens for 12 questions over an 850-token Qwen3.8 caption. On one RTX PRO 6000 Blackwell Max-Q, d3 answered
about 5 questions per second, and an engine took up to a minute and a half to start, less with a warm compile
cache. Both numbers come from local runs on 2026-11-19. The smaller Decision 3.0 models, such as d3-flash and d3-mini, read through the same
vLLM strategy, so they should need only a registry entry. Other models need qualification first; see the
[shared decision transform](../../inference/README.md#typed-decisions).

## Not yet

- Video states. d3 reads video too, through the same vLLM strategy, so a verification pass over shortlisted
  clips can reuse the transform once it passes media.
- Hosted decision endpoints, such as GPT-6 Luna Decisions through OpenRouter. The question sets render
  System One requests already (`decision_questions.system_one_questions`).
- Calibration against labeled clips, and a selection or export step that records the filter it applied.
