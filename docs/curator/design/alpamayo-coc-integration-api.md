# Alpamayo CoC API: Cosmos Curator Integration Contract

**Status:** Adopted component integration contract

**Target package:** `coc-autolabeling 2.0.0`

## Summary

The model-free planning API for the
[Alpamayo Chain-of-Causation (CoC) Autolabeler](https://github.com/NVlabs/alpamayo-coc-autolabeler) lets
Cosmos Curator (Curator) reuse the maintained CoC implementation within its episode workflow. Compatible changes
reach Curator through package releases without maintaining a separate port.

The `prepare_coc_events()` call turns prepared episode motion into event requests with sampling ticks
and prompt messages before camera media is loaded. The Alpamayo team owns the CoC component and its release; the
Curator team owns motion preparation, model/media binding, inference, response acceptance, and result storage.

This document summarizes the component contract and the tested caller configuration. The adopted package version's
upstream contract defines component behavior. Contract-affecting package or Curator policy changes require
reconciliation here, including compatibility and result identity.

Adoption here records the integration boundary, not completed production integration. Package/artifact qualification,
supported recipe design, and implementation remain separate work.

## Background and motivation

Curator prepares multimodal episodes with camera video and ego trajectories. Alpamayo provides motion rules, event
selection, and prompts; its keyframe selection chooses anchors for subsequent camera-frame sampling.

The documented standalone workflow uses TrajData for dataset formatting and caching, passes meta-action and
keyframe files between stages, and writes event results as YAML.

Curator already manages episode preparation, media access, model execution, and result storage. Routing its
episodes through the standalone workflow would introduce another dataset adapter and cache, intermediate file
handoffs, and separate result ingestion.

A library API lets Curator plan events before loading video and run inference in its existing workflow, while
keeping one upstream implementation of the CoC rules and prompts.

## Ownership

```text
Curator: prepared motion
  → Alpamayo CoC: event and request planning
  → Curator: media, inference, storage
```

| Owner | Responsibility |
| --- | --- |
| Alpamayo team | Component API, packaging, and release; meta-actions and cleaning; event selection; context sampling; messages; output schema |
| Curator team | Motion preparation and calibration; clocks; model/media binding and decoding; inference settings; parsing and response acceptance; result identity, persistence, and recovery |

## Requirements

The adopted component requirements are:

- Provide a lightweight CPU-only install; importing and planning must not initialize dataset, GPU, or model clients.
- Return typed event requests and sampling ticks before camera media is loaded.
- Use explicit motion conventions and deterministic ordering.
- Share motion rules, sampling, rendering, and request helpers with the standalone workflow, retaining its CLI and dataset support.
- Version result-affecting behavior and let callers identify the component build or revision they execute.

The 2.0.0 planning API covers ego longitudinal and lateral actions. Lane/map derivation, ranking, balancing,
repair prompts, and inference are outside the component API.

## API contract

Given prepared motion, `prepare_coc_events()` derives action spans, selects candidates, and returns requests with
sampling ticks and prompt messages. It reports selected candidates without complete motion context separately;
Curator binds media and runs inference.

### Signature and behavior

The public surface is exposed through `coc_labeling.api`:

```python
def prepare_coc_events(
    xy: np.ndarray,
    heading: np.ndarray,
    velocity_xy: np.ndarray,
    *,
    selected_actions: Sequence[str] | None,
    min_duration_ticks: int,
    min_start_tick: int,
    max_start_tick: int,
    timing: EventTiming = DEFAULT_EVENT_TIMING,
) -> CocEpisodePlan: ...
```

Selection settings are required; the API does not assume a fixed episode length or a 20–135 start range.
`selected_actions=None` selects `EGO_META_ACTIONS`, the 14 ego longitudinal and lateral actions; an empty sequence
selects none. Accept canonical `snake_case` names from `EGO_META_ACTIONS` and raise `ValueError` for unknown or
lane/map names on this ego-only entrypoint. `ALL_META_ACTIONS` retains the upstream vocabulary for standalone use.

`EGO_META_ACTIONS` contains `gentle_acceleration`, `strong_acceleration`, `gentle_deceleration`,
`strong_deceleration`, `maintain_speed`, `stop`, `reverse`, `reverse_right`, `reverse_left`, `steer_right`,
`steer_left`, `sharp_steer_right`, `sharp_steer_left`, and `go_straight`.

Select every span with the requested action, `end_tick - start_tick >= min_duration_ticks`, and
`min_start_tick <= start_tick <= max_start_tick`. Require integer bounds, excluding booleans, with
`0 <= min_start_tick <= max_start_tick` and `min_duration_ticks >= 1`. Malformed motion, timing, or selection,
including invalid bounds, raises `ValueError`.
Order `events` by `(start_tick, end_tick, action)`.

Identical prepared inputs, effective settings, and component builds produce identical plans within a qualified
dependency environment. The call performs no episode data I/O, holds no episode state, and can be called independently
by parallel workers.

`excluded_candidates` is `tuple[MetaActionSpan, ...]`, ordered by the same key as `events`. It contains selected
spans lacking complete motion context, the only exclusion reason; do not pad or clamp windows. Together, `events`
and `excluded_candidates` distinguish no qualifying actions from selected candidates lacking complete motion context.

### Inputs and timing

| Input | Convention |
| --- | --- |
| `xy` | Finite `(N, 2)` world-frame positions in metres |
| `heading` | Finite `(N,)` radians, counterclockwise from world +X, representing vehicle forward |
| `velocity_xy` | Finite `(N, 2)` world-frame velocities in metres/second, at the same reference point as `xy` |
| Sampling | Matching lengths, `N >= 2`, represented on a uniform 10 Hz grid; tick zero is the first grid sample |
| Spans | Half-open filling; duration is `end_tick - start_tick`; see versioned endpoint behavior below |

Use one right-handed planar world frame for all arrays. Curator establishes the physical reference point,
coordinate conversion, and capture-time origin before calling. The direct API evaluates the full supplied
trajectory; standalone scene clipping/rebasing remains separate. Heading may be wrapped or continuous; consecutive
heading changes use equivalent wrap-safe deltas for steps smaller than π.

The 2.0.0 planning API supports only `DEFAULT_EVENT_TIMING`, equivalent to
`EventTiming(history_s=2.0, future_s=6.0, sample_interval_s=0.5)`; other settings raise `ValueError`.
Callers use the returned ticks rather than reconstructing sampling. Each event is anchored at the selected span's
`start_tick` (`e`). Frames sample the surrounding context; the speed context includes one additional future sample:

| Context | Motion ticks | Samples |
| --- | --- | --- |
| Frames and meta-actions | `e + [-20, -15, ..., +55]` | 16 at 2 Hz, covering `[-2 s, +6 s)` |
| Speed | `e + [-20, -15, ..., +60]` | 17: five history samples including the anchor, then twelve future samples |
| Required coverage | `e >= 20` and `e + 60 < N` | Includes the final speed sample |

On the 10 Hz grid, `DEFAULT_EVENT_TIMING` has `history_ticks = 20`, `future_ticks = 60`, and
`sample_interval_ticks = 5`.

Any extension of the supported timing domain must specify valid tick/interval combinations and qualify the
corresponding sampling and prompt text.

### Outputs

The public surface includes:

| Export | Contents |
| --- | --- |
| `MetaActionSpan` | Canonical `action`, `start_tick`, `end_tick`, and derived `duration_ticks` |
| `EventTiming` | `history_s`, `future_s`, `sample_interval_s`; derived `history_ticks`, `future_ticks`, `sample_interval_ticks`, `sampled_fps`, `num_frames`, `num_speed_samples` |
| `DEFAULT_EVENT_TIMING` | Supported timing setting |
| `CocEventRequest` | `action`, `start_tick`, `end_tick`, `frame_ticks`, `speed_ticks`, `meta_action_text`, `ego_text`, `messages` |
| `CocEpisodePlan` | `num_ticks`, `longitudinal_spans`, `lateral_spans`, `events`, `excluded_candidates`, `timing`, `prompt_version`, `prompt_sha256` |
| `prompt_identity(timing=DEFAULT_EVENT_TIMING)` | Motion-free accessor returning `(prompt_version, prompt_sha256)` |
| `EGO_META_ACTIONS` | The 14 canonical ego actions accepted by this API |
| `ALL_META_ACTIONS` | Full upstream canonical vocabulary, including lane/map actions |
| `OutputSchema` | Upstream Pydantic model; the response has one explanation at `ego_behavior_schema.effect_on_ego_behavior` |

`longitudinal_spans` and `lateral_spans` contain full-trajectory `MetaActionSpan` records. Each motion-covered
selected span yields one `CocEventRequest` in `events`.
`sampled_fps = 1 / sample_interval_s` is the requested frame rate, distinct from the 10 Hz motion tick rate.
Records are frozen dataclasses with tuple collections, but their message dictionaries are mutable and fresh per
request. Bind media without mutating a retained plan, for example by copying or constructing binding messages.

The request's sampling ticks and rendered motion text also allow custom prompts without parsing upstream messages
or reproducing motion rendering. Custom prompts need their own prompt/schema identity.

Messages retain upstream's `{"role", "m_type", "content"}` form. The caller binds media and converts the messages
to its model's chat format, preserving their contents and order; that conversion stays outside the package. The baseline
prompt assumes a forward-facing camera.

Bind the frames selected by `frame_ticks` in their returned order, preserving the 16-frame context at `sampled_fps`
(2 fps). Do not introduce further temporal sampling or drop requested frames during preprocessing. Normal spatial
preprocessing or resizing remains a consumer-qualified choice, as does encoded video versus ordered image blocks.

The plan's `prompt_version` and `prompt_sha256` identify the static prompt template, rendered timing text, output
JSON schema, and fixed motion-text wording and formatting policies using a package-documented canonical serialization.
Identity changes when output-affecting prompt or schema content changes.
Each plan's identity matches `prompt_identity(timing=plan.timing)`.
Dynamic motion text is reproducible from prepared motion, effective settings, and the pinned component build;
callers record input and media provenance. Explanations describe the anchor-centered driving context; distinct
action records at the same anchor can have identical prompt messages and sampling ticks.

### Versioned compatibility and prompt policy

The 2.0.0 planning API preserves the standalone motion rules and baseline prompt behavior for equivalent ego-only
inputs. Standalone scene clipping/rebasing can produce a different event population from full-trajectory API planning;
request conformance is assessed on equivalent prepared inputs and selections. In this version:

- Spans retain upstream's terminal `N-1` endpoint. Longitudinal `stop` intervals are subtracted from lateral spans
  during derivation, before candidate selection. For a span ending at `N-1`, half-open filling excludes tick `N-1`;
  this preserves the standalone baseline behavior.
- `meta_action_text` fills `longitudinal:` from longitudinal spans and renders
  `lateral: Not Available, lane: Not Available`. Lateral spans still select anchors.
- Messages contain one system entry and seven user entries, with exactly one unbound video slot
  (`m_type="video"`, `content=None`). Upstream groups the user entries into one chat message with ordered content
  blocks.
- The baseline prompt retains its lateral-sign wording and lane-prior guidance. The motion projection
  `-vx*sin(heading) + vy*cos(heading)` is left-positive, while the baseline text describes positive lateral speed as
  rightward. Curator does not silently correct that wording. Corrections require a new prompt version/identity,
  conformance review, and label-quality validation.
- Conformance fixtures compare rendered text exactly in a qualified dependency environment, preserve signed-zero
  formatting, and compare numerical motion values within stated tolerances. Coverage includes heading wraparound
  across ±π. Reusable fixtures are supplied in the package's source archive; their presence in a wheel is not assumed.
  Use the source archive corresponding to the package version being qualified, and run the checks against the
  installed artifact in the target runtime rather than importing the source tree in its place.

The component build identifies motion-rule and endpoint behavior; prompt/schema identity identifies prompt behavior.
Future behavior changes require explicit versioning and compatibility/conformance review.

## Curator inference, acceptance, and provenance

Curator owns inference settings, response handling, and result provenance. The planner does not select a model,
encode media, enforce generation settings, parse responses, or run a repair pass.

Its public `OutputSchema` describes the response shape but permits empty or whitespace-only `effect_on_ego_behavior`.
Requiring nonblank text is a consumer acceptance policy. The tested integration used schema-constrained generation and
direct JSON parsing, followed by schema validation and the nonblank check. The supported recipe design will define
the qualified model/media bindings, decoding profiles, response normalization and acceptance policies, failure
handling, and result-identity contract.

Caller responsibilities include:

- Validate responses against `OutputSchema` and record additional acceptance checks and any normalization applied.
- Retain the original response and a valid or invalid outcome for each generated event. Keep incomplete-context
  exclusions separate from model-output failures; account for every planned event, including execution errors.

Schema validity and nonblank text do not establish semantic quality.

Record `coc_labeling.__version__`, `coc_labeling.component_source_sha256`, and the plan's `prompt_version` and
`prompt_sha256`. Alongside them, record model revision, media binding/preprocessing, effective backend generation and
chat-template settings, parsing and acceptance policies, selection/timing, input provenance, and custom-prompt identity.
The component's prompt hash does not identify those caller choices. A source checkout can report a null component
digest; that alone does not identify an immutable build. Record its revision and working changes when using such a
checkout.

### Tested Qwen/vLLM configuration

The tested profile used schema-constrained JSON generation with temperature 0, top_p 1, repetition_penalty 1,
max_tokens 4096, presence_penalty 0, min_p 0, and disabled top_k; requested top_k=-1 became effective top_k=0
in the tested vLLM greedy runtime. The chat template used `enable_thinking=False`, and the model processor used
`do_sample_frames=False` to preserve the requested frame selection. These settings describe the tested caller
binding, not component API requirements or a reference-model parity claim.

### Illustrative caller example (Qwen/vLLM)

This example illustrates one caller-hosted inference binding using the tested Qwen/vLLM configuration above.
The media and inference helpers are illustrative, not recipe/runtime interfaces. The adapter applies the described
chat-template and model-processor settings and records effective backend settings separately from the supplied
parameter dictionary.
Starting selection at tick zero is valid for otherwise valid `N >= 2` inputs; selected candidates lacking context appear in
`excluded_candidates`.

```python
import coc_labeling
from coc_labeling.api import OutputSchema, prepare_coc_events
from pydantic import ValidationError


def label_episode(xy, heading, velocity_xy, *, model_binding, media_binding):
    selection = dict(
        selected_actions=None,  # All ego actions.
        min_duration_ticks=10,
        min_start_tick=0,
        max_start_tick=len(xy) - 1,
    )
    plan = prepare_coc_events(xy, heading, velocity_xy, **selection)
    generation = dict(
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.0,
        max_tokens=4096,
        top_k=-1,
        presence_penalty=0.0,
        min_p=0.0,
        structured_outputs={"json": OutputSchema.model_json_schema()},
    )
    result = dict(
        identity=dict(
            package_version=coc_labeling.__version__,
            component_source_sha256=coc_labeling.component_source_sha256,
            prompt_version=plan.prompt_version,
            prompt_sha256=plan.prompt_sha256,
        ),
        # Also record caller provenance and effective settings as described above.
        num_ticks=plan.num_ticks,
        longitudinal_spans=plan.longitudinal_spans,
        lateral_spans=plan.lateral_spans,
        events=[],
        excluded_candidates=plan.excluded_candidates,
    )
    if not plan.events:
        return result  # Preserve plan identity and exclusions without inference.
    frame_ticks = sorted(
        {tick for event in plan.events for tick in event.frame_ticks}
    )
    frames_by_tick = load_selected_frames(frame_ticks, media_binding)
    for event in plan.events:
        frames = [frames_by_tick[tick] for tick in event.frame_ticks]
        messages = bind_video(event.messages, frames, plan.timing, media_binding)
        response = infer(messages, model=model_binding, generation_settings=generation)
        try:
            label = OutputSchema.model_validate_json(response)
            if not label.ego_behavior_schema.effect_on_ego_behavior.strip():
                raise ValueError("blank effect_on_ego_behavior")
        except (ValidationError, ValueError) as error:
            outcome = dict(event=event, status="invalid", response=response, error=str(error))
        else:
            outcome = dict(event=event, status="valid", response=response, label=label)
        result["events"].append(outcome)
    return result
```

The helpers preserve message content/order and bind the requested frames without mutating the plan. Transport,
media, and inference exceptions are execution failures: the caller's runtime supplies retry/recovery and terminal
error accounting. The example only shows per-event response validation and does not define persistence or retries.

## Packaging and adoption

`coc-autolabeling` has a lightweight core (NumPy, pandas, Pydantic); the package metadata defines supported Python and
dependency ranges. Planning does not require TrajData, Torch, or a model runtime. Curator installs only the core and
supplies its own inference runtime; the standalone CoC workflow and other optional dependencies are installed through
package extras documented upstream.

Helper boundaries, intermediate representations, and caching remain upstream implementation choices; observable
compatibility is required rather than a particular evaluation order.

Supported Curator adoption will pin the published 2.0.0 artifact as an optional dependency through Pixi.
Package integration, artifact qualification, and any recipe kind are separate delivery work.
Distribution availability and channel are adoption prerequisites.

## Remaining implementation qualification

The component contract is adopted. Implementation qualification and supported recipe design still need to establish:

- The source trajectory's physical reference point and coordinate/clock mapping, with `xy` and `velocity_xy` referring
  to the same point and `heading` representing vehicle forward.
- Motion preparation appropriate to the source. The tested Curator approach used nearest-pose sampling onto a 10 Hz
  grid, velocity derived from selected source timestamps, and heading projected from the declared body-forward axis.
  This is an exercised caller approach, not a universal library requirement or proof of exact TrajData equivalence.
  Any equivalence claim must compare the relevant source adapter's interpolation and velocity calculation.
- Before adoption, qualify the selected package artifact and dependency environment in Curator's runtime using
  planning API/conformance checks. Existing functional inference evidence may be reused only where its applicability
  to the artifact and binding is established; changes affecting inference behavior require targeted revalidation.
  Qualification also covers result identity and operational persistence/recovery. These checks alone do not establish
  label quality, reference parity, or engine-crash recovery. Qualification of upstream standalone workflows is
  separate from planner-only consumption.

## Appendix: considered three-stage API alternative

A stage-based prototype was also evaluated, separating motion derivation, candidate selection, and prompt
construction. These illustrative calls show the alternative's shape; they are not proposed public exports.

| Stage | Illustrative call |
| --- | --- |
| Motion derivation | `derive_meta_actions(xy, heading, velocity_xy)` |
| Candidate selection | `select_event_candidates(spans, **selection)` |
| Request construction | `build_coc_event_prompt(meta, heading, velocity_xy, anchor, timing=timing)` |

| Consideration | One episode call | Three stage calls |
| --- | --- | --- |
| Composition | Package owns ordering and coverage | Caller wires stages and assembles the plan |
| Filtering | Filter requests before media/inference | Filter candidates before request construction |
| Versioned surface | One call plus its records | Three calls plus their intermediate records |
| Independent use | Full planning workflow | Derivation or selection alone |

**Decision: Adopted.** Use one episode call because Curator needs the complete planning workflow. It keeps
composition and motion-window accounting inside the package while supporting caller-side camera filtering,
inference batching, and request retries.

Stage logic remains independently testable upstream. Exposing separate stage APIs to other consumers would require
its own types, validation, compatibility policy, and tests.
