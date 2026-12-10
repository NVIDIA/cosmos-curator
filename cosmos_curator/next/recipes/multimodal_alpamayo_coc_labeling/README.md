# Alpamayo CoC labeling

`multimodal-alpamayo-coc` enriches source-window episodes in an `episodes.lance` table with driving-event
annotations while preserving the original columns and media references.
See the [recipe design](../../../../docs/curator/design/multimodal-av-alpamayo-coc-labeling.md)
for the input, clock, selection, result and recovery contracts.

## Before you start

Obtain a qualified record schema 6 / media contract 10 source-window snapshot from the source owner, with
standalone camera and MCAP indexes, sensor timestamps, one declared forward camera, and an RFU-body to
local-ENU ego trajectory. Metadata readiness does not establish source calibration.
The camera and ego keys, topic and frame must match the table's descriptors; the ego type must be `egotrajectory`.

Use the default runtime image and its `default` Pixi environment, which includes the `alpamayo-coc` feature.
It installs the base `coc-autolabeling==2.0.0` wheel from PyPI, without upstream extras.
Stage the registry-pinned model assets locally.
Preparation and inference workers must use this environment and access that model directory at the same
local path, including processor and tokenizer files. Missing worker-local assets abort the attempt;
driver validation does not establish their availability on workers.

Event preparation requires the image's H.264 encoder (`libopenh264`), which is absent from the
royalty-free redistributable image.

## Run the recipe

The `tools` environment can generate, validate and render configuration without CoC.
Replace the example input location and sensor declarations before validating. Run the final command
inside the default runtime image.

```bash
pixi run -e tools cosmos-curator pipeline template multimodal-alpamayo-coc > coc.yaml
# Edit coc.yaml for the supplied indexed episode table and its descriptors.
pixi run -e tools cosmos-curator pipeline validate coc.yaml
pixi run -e tools cosmos-curator pipeline render coc.yaml
pixi run --as-is -e default run-pipeline coc.yaml --json
```

With a local table and staging root, storage discovery may scan the entire table's media metadata even
when one fragment is selected. Processing still uses the pinned snapshot.

## Configure the workload

The template defaults to `model.variant: qwen3_8_27b_fp8`. Select `qwen3_8_27b` for Qwen BF16
or `cosmos3_nano` for Cosmos3-Nano BF16. GPU memory must accommodate weights, context and batching;
use `execution.tensor_parallel_size` to distribute a model across GPUs.

The generated template includes bounded starter overrides:

```yaml
execution:
  inference_concurrency: 1
  max_events_per_episode: 16
  max_fragments: 1
```

These override the configuration defaults. Set `max_fragments: null` explicitly to select all pending
fragments in a new attempt. `selected_actions: null` enables all installed component actions;
`[]` selects none and skips model-directory validation, inference setup and codec preflight.
With actions enabled, even a zero-event selection can start model actors.

Storage credentials come from `execution.storage_profile` or the runtime environment; keep credential
values out of config. The staging root defaults to
`<episodes.lance parent>/staging/multimodal-alpamayo-coc`.

Preparation reads and decodes media in CPU tasks with per-process processor caches. CPU/memory reservations
guide scheduling; they are not heap limits, and there is no separate preparation I/O cap.
Fragment limits do not bound concurrent episodes. Raise `preparation_memory_bytes` together with byte/event
limits; see [execution configuration](config.py) for sizing guidance.

## Choose a labeling mode

`labeling.mode: upstream` is the default and uses Alpamayo's prompt and explanation schema.
`labeling.mode: custom` uses Curator-defined instructions and four nullable analyses.
The upstream prompt has a known lateral-sign mismatch: supplied motion is left-positive, while the prompt
describes positive as rightward. Keep this limitation in mind when interpreting upstream outputs.

Run modes sequentially. Each has separate output/recovery namespaces and repeats preparation and inference.
The same result key and staging root can be used across modes:

```bash
pixi run --as-is -e default run-pipeline coc.yaml --set labeling.mode=upstream --set output.result_key=modes_v1 --json
pixi run --as-is -e default run-pipeline coc.yaml --set labeling.mode=custom --set output.result_key=modes_v1 --json
```

Custom labeling supports an optional inline system prompt:

```yaml
labeling:
  mode: custom
  system_prompt: |
    Analyze the selected driving action using the supplied video and motion context.
    Return critical_components_analysis for relevant visible actors or objects,
    ego_vehicle_motion_analysis for the supplied motion, trajectory_analysis for
    observed path and road context, and chain_of_causation for supported causes.
    Use JSON null when evidence does not support a field. Do not predict future events.
output:
  result_key: prompt_trial
```

The override replaces only the system message and must match the enforced four-field `StructuredAnnotation`
schema. Context and acceptance remain code-owned; there are no template variables. Omit `system_prompt`
to use packaged instructions. Overrides require a base result key that does not start with `default`
and are rejected in upstream mode. A changed prompt requires a fresh result key.

## Read the results

Results are stored in `alpamayo_coc_upstream_<effective_result_key>_<model>_v1` or
`alpamayo_coc_custom_<effective_result_key>_<model>_v1`, with an `_metadata` companion.
Here `<model>` is the model profile key.

Upstream success requires direct schema-valid JSON with a nonblank explanation; fenced JSON is not repaired.
Custom results store `annotation` instead of `explanation`. All four fields accept nonblank strings or null;
an all-null object succeeds, and a literal `"null"` string counts as present.
Structural success and field presence do not establish semantic correctness.

Capture `--json` output for the resolved config, result contract and selected-fragment outcome totals,
including recovered results. The summary reports each custom analysis's non-null presence;
use `alpamayo_coc.events.get("success", 0)` as the denominator and distinguish successful annotations
from those with non-null `annotation.chain_of_causation`.
`alpamayo_coc.error_types` counts both episode and event error occurrences, so its sum is not a failed-episode count.

Per-event `prompt_token_count` records the engine's input count when available; assembly warns on
preparation/engine count differences. Over-budget events have no engine count.
The summary records prompt source and hash; Lance rows record the contract digest.
Media, prompts and responses retain scene information, and `resolved_config` retains inline instructions.
Follow the design's [privacy guidance](../../../../docs/curator/design/multimodal-av-alpamayo-coc-labeling.md#v1-limitations).

## Resume and handle failures

Resume with the same config and staging root. Saved selections remain unchanged; completed episode
checkpoints skip preparation and inference. Failure before selection-wide regroup and episode assembly
can replay uncheckpointed model requests. Changed result-defining settings and reruns of terminal
failures require a fresh result key.

Preparation checks prompt tokens plus the output allowance against the context before encoding.
An `over_budget` event skips encoding and inference while successful siblings remain available.
Invalid media, inconsistent prepared frame dimensions and unsupported motion produce an episode preparation
error. Missing dependencies and unexpected runtime, systemic storage or exhausted transport failures abort
the attempt. Execution caps can be raised on resume; exceeding them aborts without silently truncating work.
See the design's [failure boundaries](../../../../docs/curator/design/multimodal-av-alpamayo-coc-labeling.md#failure-boundaries).

Unchanged resumes may repeat a deterministic engine failure. There is no recipe option to skip a single
episode; repairing the runtime and resuming is the expected route. Narrowing action/start-tick selection
is a broader workaround affecting every episode and requires a fresh result key; the same staging root
can be reused. Changing only the result key does not repair the failing work.
