# Curator Next: Filters

[`next.filters`](../../../cosmos_curator/next/filters/) owns shared frame scoring, source rejection rules, and the
persisted shape of filter results. Its metadata gates judge a source from probed metadata, so a host evaluates them
right after the probe and never decodes a source they reject.
[Video cut](curator-next-video-cut.md#source-gates-source-filters-and-rejected-sources) is the reference host.
Frame-filter plugins sample native-resolution decoded frames through a host-owned collector. The built-in
`blockiness` and `motion` plugins run inside the host's existing PyAV decode task. The `aesthetic` and `object_presence`
plugins prepare frames in that same pass and evaluate them in dedicated GPU actors. Video-cut and clip-scores use the
same actor stage implementation. None of these plugins adds a second decode.

## Decision and rationale

- **Gate before decoding.** Duration, frame rate, and resolution run first from the cheap probe, so a source they
  reject is never indexed. A passing source is packet-indexed once if a bit-rate gate or frame filter is configured.
  The bit-rate gate runs before filters and decode, and the same index serves frame sampling.
- **Pure decisions.** [`gates.metadata_rejection`](../../../cosmos_curator/next/filters/gates.py) checks probe metadata
  and `gates.bit_rate_rejection` checks the indexed video rate. Both return the first applicable `GateReason`, or
  `None`, without adding a pipeline stage.
- **Shared semantics, host wiring.** This package owns what each gate means, its configuration, and the reason a host
  persists. A host owns where it calls the gates, how it persists a rejection, and which of its execution paths accept
  gates.
- **Structural plugin interface.** A plugin implements `FrameFilter` without inheriting a base class. Its import-light
  configuration owns identity, sampling, decision settings, device placement, the decoder side data its plugin reads,
  and contract; its runtime object owns preparation and evaluation. `prepare` receives a `FilterFrame`: the decoded
  frame, the stream's codec name, and an RGB conversion made on first use and shared by every plugin that selected that
  frame, so a frame is converted at most once and only when a plugin asks for RGB. The host's collector enables every
  declared kind of side data before the codec opens. Each built-in is a package with the two halves in separate
  modules: `config.py` beside `plugin.py`
  (for example [`blockiness/config.py`](../../../cosmos_curator/next/filters/blockiness/config.py)).
  The split is what keeps configuration import-light, because a plugin imports OpenCV or the detector and a
  configuration must load on the driver without either. A package `__init__` therefore imports neither module. The
  fields every filter shares (`FilterConfigBase`) and the uniform-rate sampling fields and identity
  (`RateSampledFilterConfig`) live in [`config_base.py`](../../../cosmos_curator/next/filters/config_base.py), and
  [`config.py`](../../../cosmos_curator/next/filters/config.py) unions the per-filter configs into the block
  configuration and owns the decision rule.
- **One host decode.** `FilterFrameCollector` selects frames on the sensor library's presentation timeline and accepts
  each selected frame from the host's existing decode loop. CPU plugins keep only compact prepared values. Each GPU
  plugin receives one transient Arrow frame column prepared during that same loop.
- **One GPU stage per plugin.** A `FrameFilterStage` actor owns one plugin model and one execution allocation. This
  isolates model lifecycle, resource tuning, retries, and operator statistics while retaining generic filter ordering
  and decision semantics.
- **Workload values and persistence stay with the host.** The package owns plugin contracts, ordering, evaluation,
  and count-based decision rules. Each recipe chooses the configured filter list and threshold values, then owns its
  result binding and how a shared rejection becomes a durable outcome.

## Built-in filters

The built-in mechanisms are source gates, blockiness, motion, aesthetic scoring, and object presence.
The sections below explain what each mechanism does and what it is for, with links to configuration, exact semantics,
and calibration where applicable.

### Source gates

- **What.** Reject a source whose probed duration, frame rate, resolution, or indexed video bit rate is outside the
  configured bounds.
- **How.** [`gates.metadata_rejection`](../../../cosmos_curator/next/filters/gates.py) checks cheap probe fields first.
  With `min_bit_rate_bps` set, a passing source is packet-indexed once, then `gates.bit_rate_rejection` checks its
  video rate. A source whose rate cannot be measured passes the bit-rate gate.
- **What for.** Remove sources that are too short, too long, too low in bitrate or resolution, or at the wrong frame
  rate, using a cheap probe and, for the bit-rate bound, one packet index before any decode.
  Quality judged from pixels belongs to the frame filters.
- **Details.** [Configuration](#configuration), [Gate semantics](#gate-semantics-and-reason-names).

### `blockiness` (CPU, frame filter)

- **What.** Score how visible block-compression artifacts are in a media item's sampled frames.
- **How.** For each sampled frame at native resolution, compare luminance edge strength on 4-, 8-, and 16-pixel block
  boundaries with edge strength inside the blocks, then scale the result to a 1280x720 reference size so frame size
  does not move the score. The media item's score is the mean of the frame scores weighted by the sampling grid; higher
  means more blocking. With `max_score` set, the filter passes at or below it. Without it the score is recorded and
  decides nothing.
- **What for.** Reject, or at least measure, heavily compressed footage, a pixel-level quality property that the
  metadata gates do not read. It runs inside the host's decode pass, so it adds no second decode and needs no GPU.
- **Details.** [Frame-filter configuration](#frame-filter-configuration).

### `aesthetic` (CUDA, score-only)

Use `kind: aesthetic` and a result `name`. The plugin samples at a fixed 1 fps with no sample floor and records
the minimum per-frame prediction, independent of grid weights. Preparation uses CLIP's antialiased bicubic resize
and center crop to transport 224 × 224 RGB frames. The actor loads the registered CLIP vision tower with its projection
(not the text tower) and the aesthetic head through
[plain model modules](../../../cosmos_curator/models/README.md), and applies CLIP normalization on the GPU. The legacy
CLIP and aesthetic adapters keep their own copies of the resize and center crop, the normalization constants and the
head. A CPU test checks the resize and crop against the legacy transforms, a second CPU test checks the vision tower
and its normalization against the full CLIP model's image features, and a GPU test checks the head on real weights end
to end, giving the legacy scorer the same CPU crops. Legacy resizes on the GPU, where a pixel can round one level apart
from the CPU result, and a second GPU test bounds that difference to one level. Preflight requires `model.safetensors`
at the root of the staged `aesthetic_scorer`
directory, the file the head loader opens. The score is bound to both checkpoint revisions. The Next frame grid defines
which frames are scored; it need not pick the same frames as the legacy pipeline.

### `motion` (CPU, frame filter)

- **What.** Score how much the picture moves, from the motion vectors the decoder exports, with no RGB conversion.
- **How.** [`motion/plugin.py`](../../../cosmos_curator/next/filters/motion/plugin.py) takes every display frame
  the packet index lists; the index lists only the frames a decode presents after the edit list,
  so motion never reads a frame the edit list hides.
  A frame's score is its mean vector length per pixel divided by `W + H`, a fraction of the frame's
  width plus height: each block adds its clipped area times its vector length, and area no vector covers adds 0.
  The item score averages frames with vectors, excluding the first frame and any frame whose preceding timestamp step
  differs from the median step by at least half that median. A frame without vectors is not counted as still.
  Vector lengths depend on the encoder and frame interval, so scores compare within one encoder and frame rate.
- **Domain.** Motion accepts MPEG-1, MPEG-2, MPEG-4 Part 2, and H.264 with progressive I/P pictures throughout.
  This is exact for clips encoded through FFmpeg's libopenh264 wrapper: it uses one temporal layer, producing I/P
  pictures where every frame is a reference.
  Picture types do not show which frame a P picture predicts from. Motion still averages an H.264 stream whose
  P pictures predict from older frames as if every vector spans one frame interval. This can happen when an encoder
  uses several reference frames (the defaults for GStreamer's x264enc and x264's zerolatency tune), when a P picture
  is not a reference, or when a P picture is decoded out of display order. The error depends on the content, not only
  on the encoder, so comparing clips from the same encoder does not account for it. Motion also scores a field-coded
  or MBAFF H.264 picture that FFmpeg reports as progressive from SEI picture timing.
  When an H.264 sequence parameter set crops the left or top edge, vector positions stay on the uncropped picture,
  offset from the frame by the crop FFmpeg applies, so motion counts the cropped-away band and misses an equal band
  along the opposite edge. libopenh264 crops only the right and bottom edges, which the clipping to the frame excludes.
- **Unchecked H.264 cases.** Motion does not detect the H.264 cases above, so they score with that error and no
  warning. If motion must score H.264 from an encoder other than libopenh264, add a domain check that nulls these
  streams. The sequence parameter set (SPS) shows whether a stream allows several reference frames or field coding,
  and whether it crops the left or top edge.
  A picture's NAL and slice headers show whether it is a reference and where it falls in display order.
- **Null score.** An item outside the domain, or with no eligible frame carrying vectors, scores null. A deciding
  motion filter passes at or above `min_score` and fails on null, so it fails every source outside the domain.
  Video cut rejects the source only if the combined decision fails. In `any_pass` mode, another passing filter keeps
  it. A score-only filter records null; clip-scores records the scorer as `not_measurable`.
- **Details.** `kind: motion` takes `name` and an optional non-negative `min_score` only; it has no sampling settings,
  and no threshold ships as a default. A score-only entry:

```yaml
    - kind: motion
      name: motion
```

### `object_presence` (GPU, frame filter)

- **What.** Measure how much of a source contains at least one object of the configured COCO categories.
- **How.** The host prepares each sampled frame during its decode pass, and a dedicated GPU actor runs RTMDet-m on
  it. A detection of a configured category counts when its score is strictly above `min_score`. The source score is
  the grid-weighted share of sampled frames with at least one counted detection, and the filter passes when that share
  reaches `min_ratio`. Without `min_ratio` the score is recorded and decides nothing.
- **What for.** Keep sources where the target object appears across enough of the footage, rather than in a single
  frame. `person` is the COCO category and not a hand detector, so it can count a person in a poster and miss a
  partly occluded hand. The detector's label set is closed, so another category needs new detector weights or a new
  filter kind.
- **Details.** [Frame-filter configuration](#frame-filter-configuration),
  [Object-presence threshold trade-offs](#object-presence-threshold-trade-offs).

Rate-sampled frame filters share one sampling rule, and all frame filters share one decision
block. CPU filters run first. A filter without a rejection
threshold is score-only: it records its score, does not participate in the decision rule, and is still evaluated on
accepted sources after earlier deciding filters have fixed accept. Unless `evaluate_all` is set, deciding filters—CPU or
GPU—are skipped once the combined outcome is already accept or reject; a fixed reject runs no further filters, and a
fixed accept runs only the score-only filters that remain. Blockiness (CPU) is deciding only when `max_score` is set,
motion (CPU) only when `min_score` is set, and object presence (GPU) only when `min_ratio` is set. Aesthetic is always
score-only.

## Configuration

A host exposes [`SourceGatesConfig`](../../../cosmos_curator/next/filters/gates.py) as one optional configuration
block; video cut names it `source_gates`. Every field is optional and an unset gate is not evaluated, but a block must
set at least one gate.

| Field | Unit and range | Rejects a source when |
| --- | --- | --- |
| `min_duration_s` | seconds, greater than 0 | its duration is shorter than the minimum |
| `max_duration_s` | seconds, greater than 0 | its duration is longer than the maximum |
| `min_bit_rate_bps` | video packet bits per second, at least 1 | its estimated video rate is below the minimum |
| `frame_rates` | non-empty list of positive integers | its rounded frame rate is not in the list |
| `min_long_side` | pixels, at least 1 | its longer side is shorter than the minimum |
| `min_short_side` | pixels, at least 1 | its shorter side is shorter than the minimum |

Validation refuses unknown keys, a block that sets no gate (it would decide nothing, yet still change the host's
contract), infinite or NaN durations, a minimum duration that rounds below 1 ns, a minimum duration above the maximum,
and a repeated frame rate. Equal duration bounds are accepted, and `frame_rates` is stored sorted. Durations are
rounded half to even onto the integer-nanosecond timeline the probe reports, with
[`next.media.spans`](../../../cosmos_curator/next/media/spans.py), and both the gates and these checks compare them
there.

No gate threshold ships as a shared default or preset at
[`SourceGatesConfig`](../../../cosmos_curator/next/filters/gates.py): which sources a workload keeps is that workload's
decision, so each configuration sets the gates it needs. Video cut keeps that decision explicit when `source_filters`
names a GPU frame filter: `source_gates.max_duration_s` is required rather than selected by the resolver. See
[Stage topology](#stage-topology). For example:

```yaml
source_gates:
  min_duration_s: 2.0
  frame_rates: [24, 30]
  min_long_side: 1280
  min_short_side: 720
```

### Frame-filter configuration

A host exposes an optional `FilterBlockConfig`; video cut names it `source_filters`. The block contains an ordered,
non-empty `filters` list plus:

- `decision`: `all_pass` (default), `any_pass`, or `at_least: N`;
- `evaluate_all`: whether every configured plugin runs after the result is already fixed (default `false`);
- each filter's unique `name`, and for a rate-sampled filter `sample_fps` in `(0, 500_000_000]` and optional
  `min_samples`. The 500 MHz cap keeps the base grid step at least 2 ns, which remains resolvable to distinct integer
  nanoseconds for any grid small enough to allocate.

`FilterConfigBase` holds what every filter configuration declares: its `name`, its device, and the decoder
`side_data` its plugin reads. `RateSampledFilterConfig` adds the uniform-rate settings, the grid rate
(`sample_rate_hz`), and the distinct-frame and prepared-payload bounds described below; filters that sample at a rate
subclass it. Motion subclasses `FilterConfigBase` directly, so the collector takes every display frame once
with weight 1.

The shared decision result uses `FilterOutcome`, a `StrEnum` whose published values remain `undetermined`, `accept`,
and `reject`. Hosts branch on those enum members rather than reconstructing this closed domain from strings.

Order is semantic: it chooses the first persisted rejection reason and which deciding filters still owe a result. Every CPU filter must
precede every GPU filter. `any_pass` and `at_least` require at least one deciding filter, and `at_least` cannot exceed
the number of deciding filters. A filter's `name` is part of its contract because it labels persisted results and
rejection reasons. Dotted overrides cannot address one list entry; replace the full list.

A rate-sampled filter's sampling starts from the media item's ascending display timestamps and probed duration.
The collector constructor first refuses an empty display timeline or one whose first-to-last span is greater than
the probed duration; equality passes.
For one frame, the sampling span is the probed duration. Otherwise it is the smaller of the probed duration and the
interval from the first timestamp through one median frame interval after the last timestamp. `min_samples` raises the
effective rate to the larger of `sample_fps` and `min_samples / sampling_span_s`; a zero sampling span keeps
`sample_fps`. The grid begins at the first frame and extends to the later of the probed-duration endpoint and half a
sample interval after the last frame. Nearest-frame selection sends ties to the earlier frame, then collapses repeated
selections into one distinct frame with an integer weight. Because the base rate is capped at a resolvable 2 ns step,
a grid-construction `ValueError` in the collector, which always supplies a positive rate and increasing bounds,
arises either after a `min_samples` floor raises the effective rate or when display timestamps place the requested grid
outside the signed int64 nanosecond range. The collector translates every such error to `UnsupportedMediaError`.

With no held last frame and a base rate no greater than half the media item's frame rate, expanding the weights gives
the same selection as `sample_closest(..., endpoint=True, dedup=False)`; above that rate, whole-duration coverage
governs. `RateSampledFilterConfig.distinct_frame_ceiling(max_duration_ns)` returns
`max(ceil(max_duration_ns * sample_fps / 1e9), min_samples or 0) + 1` using exact arithmetic. For a media item with a
non-empty display timeline, a first-to-last display span no greater than its probed duration, and a probed duration no
greater than `max_duration_ns`, the collector plans at most that many distinct frames for the filter. Transient
sampling data therefore scales with distinct frames rather than with the number of grid points over a held tail. When
the probed duration extends past the last-frame selection boundary, the collector counts the remaining grid points
arithmetically and adds them to the last frame's weight instead of materializing that tail.

The built-in blockiness filter is configured as follows:

```yaml
source_filters:
  decision: all_pass
  evaluate_all: false
  filters:
    - kind: blockiness
      name: blockiness
      sample_fps: 0.2
      min_samples: 4
      max_score: 0.3
```

`max_score` is optional and must be positive when set. With it, the filter passes at or below the threshold and rejects
above it. Without it, the plugin is score-only: `passed` is null, its result never contributes to the decision rule,
and it still runs on every source that the deciding filters accept. No blockiness threshold ships as a default.

The GPU object-presence filter is configured in the same ordered list. The two threshold tokens below are
placeholders, not shipped values; replace them with workload-calibrated numbers before validation:

```yaml
source_filters:
  decision: all_pass
  evaluate_all: false
  filters:
    - kind: object_presence
      name: car_presence
      sample_fps: 0.2
      min_samples: 4
      classes: [car]
      min_score: <calibrated-detection-score>
      # Omit min_ratio to record scores without rejecting sources.
      min_ratio: <calibrated-sample-ratio>
```

`classes` is a non-empty, distinct set of names from the RTMDet-m COCO label table. Configuration stores it in sorted
order. RTMDet postprocessing discards scores at or below
[`RTMDET_SCORE_THRESHOLD`](../../../cosmos_curator/models/rtmdet_identity.py), whose reference value is `0.001`, so
`min_score` must be at least that cutoff. [`Detections.count`](../../../cosmos_curator/models/rtmdet.py) counts
retained detections of the configured classes only when their score is strictly greater than `min_score`.
Each frame's count comes only from the at most 300 highest-scoring detections RTMDet keeps per frame
across all classes (the detector's reference cap), so a frame counts no target object when at least 300 detections of
other classes outscore every target detection above `min_score`. For each distinct prepared frame, the plugin records
whether the detector's count is nonzero. Its source score is the weighted share of the sampling grid whose count is at
least one. `min_ratio` is optional: without it, `passed` is null; with it, a score equal to or above the ratio
passes. Neither threshold has a shipped workload default.

### Object-presence threshold trade-offs

`min_score` and `min_ratio` act at different levels. `min_score` is a
per-detection confidence cutoff: lowering it can recover true objects that the
model scored weakly, but it can also count more false detections. `min_ratio`
is a source-level composition rule: lowering it retains sources where the
target appears in a smaller weighted share of the sampling grid, regardless of
why the other frames had no counted detection. Neither change is a pure
accuracy improvement; both favor recall at a precision cost.

For `classes: [person]`, RTMDet uses the COCO `person` class, not a
hand-specific signal. Examples of the resulting trade-off include:

- An overhead craft demonstration may contain useful hand action throughout,
  while cropped, rotated, or object-occluded hands are detected
  inconsistently. Lowering `min_score` or `min_ratio` may retain the source,
  through different levels of the decision.
- A product demonstration may show a presenter only at the beginning and then
  spend most of its duration on object-only close-ups. A lower `min_ratio`
  retains that source too, changing the admitted content mix rather than only
  correcting detector misses.
- A photograph, poster, or title graphic containing a person may count as
  presence even though no person is acting in the scene. Lowering `min_score`
  does not remove this kind of false positive and can add weaker ones.

Calibrate the two levels separately. First omit `min_ratio` to record
score-only results and inspect boundary sources. A candidate `min_ratio` can
then be applied directly to persisted scores; changing `min_score` requires
another inference run because the per-frame counts are transient inputs to
those scores and discarded bounding-box confidences are not stored.
Choose the final thresholds from the workload's preferred balance between
retaining marginal action and excluding object-focused or falsely detected
sources.

## Gate semantics and reason names

Video-cut runs [`metadata_rejection`](../../../cosmos_curator/next/filters/gates.py) first to check duration, rounded
frame rate, and resolution. It runs the bit-rate gate only after those probe gates pass and the packet index is
available. The first failed gate determines the [`GateReason`](../../../cosmos_curator/next/filters/contracts.py):

| Reason | Gate |
| --- | --- |
| `min_duration` | `min_duration_s` |
| `max_duration` | `max_duration_s` |
| `frame_rate` | `frame_rates` |
| `min_resolution` | `min_long_side` or `min_short_side` |
| `min_bit_rate` | `min_bit_rate_bps` |

- **Comparisons are strict.** A value exactly at a bound passes.
- **Inputs.** Duration (falling back to the container's), average frame rate (falling back to `r_frame_rate` when the
  average is missing or not positive), width, and height come from the first video stream's FFprobe metadata. A probe
  that cannot report one records a probe error.
- **Bit rate** estimates the first video stream's rate as indexed packet bits divided by the first-to-last PTS span
  extended by the last observed PTS interval, which stands in for the final packet's duration. It excludes audio and
  container overhead. A single-packet index has no measurable rate and passes the gate. An estimate of zero is compared
  with the minimum like any other rate.
- **Frame rate** is rounded with Python's `round()`, which sends halves to even: 23.976 and 24.5 round to 24, 29.97
  to 30, and 25.5 to 26.
- **Resolution is orientation-aware.** `min_long_side` compares `max(width, height)` and `min_short_side` compares
  `min(width, height)`, so `min_long_side: 1280` with `min_short_side: 720` passes both 1280x720 and 720x1280. Setting
  only one of the two checks only that side.

A frame filter's rejection uses the separate `filter:<name>` form owned by `FilterRejection`, so a query separates the
two kinds with `rejection_reason LIKE 'filter:%'`.

## Frame-filter runtime

[`base.FrameFilter`](../../../cosmos_curator/next/filters/base.py) defines four lifecycle operations:

1. `preflight()` checks driver-side prerequisites before Ray stages are constructed.
2. `prepare(frame)` reduces one sampled native-resolution frame in the host's decode loop. The `FilterFrame` is valid
   only during that call, and a plugin must not retain it. `frame.rgb()` converts to RGB on first use and returns the
   one read-only array shared by every plugin that selected the frame (a write raises `ValueError`);
   `frame.video_frame` is the decoded PyAV frame. It carries a declared kind of side data only on the frames for
   which the decoder exports it; intra frames, for example, carry no motion vectors. `frame.codec` is the stream's
   libavcodec name, which a plugin may keep, or `None` when no decoder was configured.
3. `load(batch_size=...)` initializes actor-local model state; CPU plugins implement it as a no-op.
4. `evaluate(prepared, sample)` receives each distinct frame's parallel `pts_ns` and `weights`, and returns one
   `FilterResult` for the media item being evaluated, either in the CPU host or in the plugin's GPU stage.

For frame filters, video-cut builds the [shared packet index](../../../cosmos_curator/next/media/packet_index.py)
(from the source's MP4 boxes, without decoding) before the pixel decode. The collector derives each rate-sampled
filter's grid from the presented frames' `display_pts_ns` and selects nearest presented frames. An every-frame filter
selects every presented frame directly. In both cases the collector matches the raw decoded `frame.pts` to
`display_pts_stream`.
That raw stream timeline is only for filter matching; TransNetV2 continues to receive timestamps normalized to its
first decoded frame. A sampled PTS absent from the decode is terminal invalid media, not a partial filter result.

The `blockiness` plugin computes a pure per-frame metric, defined in
[`blockiness/plugin.py`](../../../cosmos_curator/next/filters/blockiness/plugin.py). It converts RGB to OpenCV
luminance, then compares absolute adjacent-pixel differences at 4-, 8-, and 16-pixel block boundaries with a shared baseline.
The baseline averages the two axis means, skipping the first difference along each axis but retaining block
boundaries. If the baseline is below the flatness threshold, each scale keeps its raw boundary score. Otherwise it
subtracts the baseline and floors the result at zero. The metric combines scale scores with weights 0.35, 0.5, and 0.15,
then normalizes to a 1280x720 reference pixel count. The item score is the mean of the normalized distinct-frame
values weighted by their nearest-grid selection counts. It has no model or separately licensed artifact.

The `object_presence` plugin prepares each selected frame as keep-ratio BGR with a 640-pixel long side; the detector
pads it to 640x640 with value 114.

A GPU plugin prepares each selected frame according to its plugin contract. Video cut and clip-scores pack each
plugin's distinct frames, display `pts_ns`, and `weights` into a separate transient `large_binary`-backed Arrow
struct column of
[`GpuFrames`](../../../cosmos_curator/next/filters/frames.py) values. The frame part of that struct, the pixels with
their height and width and the `pts_ns`, is the shared
[`DecodedFrames`](../../../cosmos_curator/next/media/decoded_frames.py) contract; `weights` and the per-plugin column
name stay in `next/filters`. `FrameFilterStage` reads its column with `GpuFrames.from_arrow`, which reconstructs each
frame tensor by slicing the child array's data buffer with its offsets; it does not call `StructScalar.as_buffer()` or
convert frame bytes with `to_pylist()`. The struct records no dtype or channel count, so `DecodedFrames` refuses frames
that are not `uint8` with shape `(n, height, width, 3)` when a value is built. `DecodedFrames` also refuses a `pts_ns`
that does not hold one timestamp per frame, because only position pairs a timestamp with its frame. `GpuFrames`
refuses a `weights` that does not hold one weight per frame for the same reason, and `from_arrow` raises the same
error for a row whose lengths disagree or whose `pts_ns` or `weights` list holds a null entry, which the `int64`
conversion would otherwise turn into an arbitrary number. The collector refuses a prepared GPU
frame whose dtype is not `uint8` because its frame buffer and Arrow transport carry only `uint8` bytes. The stage drops
its own frame column after evaluation and nulls later GPU columns for rows whose decision no longer needs them.

The plugin loads the official `rtmdet_m_coco` checkpoint through
[`open_rtmdet_checkpoint`](../../../cosmos_curator/models/rtmdet.py). The host runs the same verified-open
operation during driver preflight, and each actor hashes and loads from that verified open handle. The model key,
checkpoint SHA-256, preprocessing, postprocessing, COCO labels, count rule, and thresholds are part of the plugin
contract. Configuration and contract rendering import only the identity module, not PyTorch or the detector.

Video-cut's `filter_results` persists one entry per evaluated plugin:

- `name` and `kind` identify the configured plugin;
- `passed` is true or false for a deciding result and null for score-only mode;
- `score` is the source-level value, or null when the plugin measured nothing in the source.

Per-frame timestamps, values, and sampling weights are transient inputs to that source score, not part of the
canonical result. A frame-level analysis therefore requires another filter run; the table retains the compact evidence
needed to audit the source decision or apply a different source-score threshold.

A null list means no frame filter ran, such as an unfiltered source or one rejected by a metadata gate. Once the
decision is fixed as reject, later filters are skipped unless `evaluate_all` is set; once it is fixed as accept, only
deciding filters are skipped and score-only filters still run. A missing configured name therefore means "not evaluated",
not "passed".

## Contract and output binding

`SourceGatesConfig.contract` is the record a host binds its output to: `behavior_version` plus the set gates only,
with durations in nanoseconds and `frame_rates` sorted. An unset gate adds no key, and a configuration without a
`source_gates` block adds nothing, so an ungated video-cut configuration is bound by its split's cutting contract
alone. With gates, video cut adds the record to its cutting contract, the append result contract that binds the span
table, so adding, changing, or removing a gate needs a new output location: append validates a table's
[binding](curator-next-checkpoint-recovery.md#table-binding-and-pending-items) when it opens the table, before
discovery or Ray starts, and refuses one bound to a different result contract.

This package owns `behavior_version` and increments it whenever the same source and settings could receive a
different decision or recorded reason, so output bound to the earlier decisions is never extended under the new ones.
That covers a changed comparison, rounding, or reason order in
[`gates.py`](../../../cosmos_curator/next/filters/gates.py), a change to how `VideoMetadata` derives a probe field, or
a change to how the packet index measures video bit rate.

`FilterBlockConfig.contract` records the decision rule, `evaluate_all`, and each plugin contract in configured order.
The blockiness contract includes its result name, algorithm and sampling identities, version, rate, sample floor, and
threshold. It uses version 2 and sampling identity `closest-frame-grid-v2`.
The aesthetic contract includes its result name, sampling identity, version, rate, and sample floor, the `min`
reduction, and each scorer model's registry key, model ID, revision, and precision. It uses version 1.
The motion contract records its name, threshold, version 1, sampling identity `every-display-frame-v1`, and reduction
`frame-mean-block-area-v1`.
The object-presence contract uses version 1 and sampling identity `closest-frame-grid-v2`. It also includes the
RTMDet-m model key and checkpoint SHA-256, sorted COCO classes, detection threshold, optional source ratio,
preprocessing and postprocessing identities, and count rule.

Adding, removing, renaming, reordering, or retuning a filter therefore requires a new output location, as does a
version change for an algorithm update that moves scores or decisions. Execution resources, actor-pool concurrency,
and actor batch size do not affect the result contract.

The transient GPU `weights` field uses Arrow `list<int64>` because its table holds one row per source and exists only
between filter stages. A table written with a different `filter_results` struct cannot receive appended rows from this
schema; use a new output location after changing the persisted result shape.

## Hosting the gates

A host adds the gates in three steps:

1. Add an optional `SourceGatesConfig` field to its configuration, and refuse it on every execution path that does not
   evaluate the gates, so output is never bound to gates that did not run.
2. Call `metadata_rejection` as soon as the probe returns and before any decode, and persist the returned reason as
   the source's rejection together with its probed measurements.
3. Add `SourceGatesConfig.contract` to the result contract its output is bound to.

Video cut declares the `source_gates` field, and refuses it without PyAV scene cuts, in its
[configuration](../../../cosmos_curator/next/recipes/video_cut/config.py). It evaluates the gates in the PyAV decode
task of [`transnetv2.py`](../../../cosmos_curator/next/recipes/video_cut/transnetv2.py), whose planner then publishes
the rejection without inference, and its [bindings](../../../cosmos_curator/next/recipes/video_cut/bindings.py) bind
the span table to the configuration's `cutting_contract`, which carries the gates' contract.

## Hosting and adding frame filters

The video-cut host:

1. exposes `FilterBlockConfig`, refuses it on paths that cannot run it, and adds its `contract` to the result binding;
2. calls each plugin's `preflight()` on the driver;
3. builds `FilterFrameCollector` from the source's packet index and duration; construction validates the display
   extent before planning any samples or allocating per-plugin buffers;
4. calls `configure_decoder` on the stream's codec context before the first decode (when a plugin declares side
   data, `offer` raises if the call is missing, but a call after decoding started goes undetected and enables no
   side data), offers selected decoded frames inside its existing decode pass,
   persists `cpu_results`, and emits one transient Arrow frame column per required
   GPU plugin;
5. runs one `FrameFilterStage` per GPU plugin in configured order;
6. combines all evaluated results with `decide` and maps a final rejection to the recipe's durable outcome.

Video-cut supports this only for PyAV TransNetV2 cutting. Fixed-stride has no frame decode, and NVDEC keeps
full-resolution frames on the GPU, so configuration validation refuses `source_filters` on both paths.

The [clip-scores recipe](curator-next-clip-scores.md) is a second host for the same plugins. It evaluates encoded
clips after transcode, shares one decode across CPU and GPU scorers, and writes raw per-clip scores into separate
fields. It accepts only score-only settings. Placement determines the scope; plugins have no file-versus-clip
switch.

To add a plugin:

1. add a package with an import-light `config.py` and an `__init__.py` that imports nothing, then add the
   configuration to the `FrameFilterConfig` union in `config.py`. The configuration subclasses
   `RateSampledFilterConfig` when the filter scores a uniform frame grid, and `FilterConfigBase` otherwise. It sets a
   unique `kind`, its device, the decoder `side_data` its plugin reads (none by default), and an optional threshold,
   and shared code reads `deciding` and the result-defining `contract` from every config. `max_prepared_bytes`
   bounds the transported prepared-frame bytes and defaults to zero when prepared values stay in the decode process;
   a rate-sampled config derives it from `max_prepared_bytes_per_sample` and provides `sample_rate_hz` for the grid;
2. implement `FrameFilter` structurally in the package's `plugin.py`, keeping recipe policy and failure mapping out
   of the plugin;
3. add the exhaustive `build_filter` registry case, importing the plugin inside that case so the registry stays
   import-light;
4. for a GPU plugin, host it with the shared `FrameFilterStage`, keep its model in a
   [plain model module](../../../cosmos_curator/models/README.md) under `cosmos_curator/models` rather than a
   `ModelInterface` adapter, and build its weight paths from registry keys in one helper that `preflight` and `load`
   both call;
5. add focused tests for preparation, evaluation, lifecycle, decision boundaries, sampling, transport, and contract
   changes;
6. record any model or checkpoint licence in the repository attribution documentation before shipping the plugin.

### Stage topology

Each configured GPU plugin gets its own Ray Data actor stage rather than sharing one process:

```text
host decode + CPU filters
  -> GPU filter A
  -> GPU filter B
  -> host planner
```

The separation costs one model copy and one Ray operator boundary per plugin. It also gives each model independent
resources, lifecycle, retry scope, and diagnostics, and allows an already-decided row's later frame payloads to be
nulled before those stages run. Combining several unrelated models in one actor would hide those ownership boundaries
and require the shared subsystem to understand model-specific resource coupling. Isolation is by actor process and
operator, not by physical GPU memory when fractional actors share a card. Revisit this topology only if measurements
show that model copies, operator boundaries, or idle pools bind, or if multiple plugins deliberately share one model
and resource lifecycle.

Prepared frame bytes remain object-store-backed views in GPU stages. A host accounts for their bounded in-flight
payload where it creates them rather than adding the bytes to each consumer's actor base-memory reservation. Each host
passes its own duration bound to `FilterBlockConfig.max_gpu_prepared_bytes`, which sums each GPU filter's
`max_prepared_bytes(max_duration_ns)`; for a rate-sampled filter that is its `distinct_frame_ceiling(max_duration_ns)`
times its `max_prepared_bytes_per_sample`. Video-cut passes the maximum source duration it uses for gate checks and
memory accounting; clip-scores passes
`execution.decode_memory_max_duration_s`, a scheduling estimate that does not reject longer clips.

When a GPU frame filter is configured, video cut requires an explicit `source_gates.max_duration_s` and refuses the
configuration when it is unset. The maximum-duration gate rejects sources longer than that value, the value is
recorded in the cutting contract, and the prepared-frame bound it implies is added to every PyAV decode task's memory
request. A generous value therefore raises every task's reservation; a request larger than every node's memory cannot
be scheduled. With CPU-only frame filters (or no `source_filters`), omitting `max_duration_s` leaves the
maximum-duration gate unevaluated.

## Differences from earlier splitters

The gates reproduce the metadata decisions of earlier splitters that applied them, with these differences:

- **Frame-filter sampling.** This design intentionally differs on short and held-tail sources: it spreads
  `min_samples` over the frames' display span, covers the full probed duration, and carries repeated nearest-frame
  selections as weights. The earlier splitter derived its sample floor from the probed duration and ended its grid
  near the last frame.
- **Bit-rate units.** Earlier splitters measured bit rate in units of 1024 bit/s, truncated to an integer. A minimum
  of N in those units is `min_bit_rate_bps: 1024 * N` here.
- **Bit-rate measurement.** Earlier splitters read FFprobe's video-stream header figure. Here every indexed source
  measures video-packet bytes over the packet presentation span, excluding audio and container overhead. These
  mechanisms can differ when a fragmented container's header figure describes only its indexed portion.
- **Missing or tiny bit rate.** Only a one-frame packet index has no measurable rate and passes here; a typed media
  refusal during indexing records a source-decode error before the gate, while any other indexing error stops the run.
  Earlier splitters substituted 4,096,000 bit/s
  (4,000 of their units) for a missing or sub-unit reported rate. Here a measured multi-frame rate, including zero
  after integer truncation, is compared directly.
- **Frame rate.** Earlier splitters read only the average frame rate. A missing or `0/0` average made their metadata
  read fail, so the source was kept without any gate, and a `0/1` average reached their frame-rate gate as 0, which
  no allowed rate matches. Here the probe falls back to `r_frame_rate` when the average is missing or not positive,
  and records a probe error only when neither is positive.
- **Unreadable metadata.** Earlier splitters kept a source whose metadata they could not read, and evaluated no gate
  for it. Here a probe that establishes a media problem (invalid data, no video stream, or no usable duration, frame
  rate, size, or codec name) records a probe error, and the source publishes no spans; a probe failure that
  establishes none, such as a timeout, is raised instead of recorded.
- **Video stream.** For a source with several video streams, earlier splitters read the last and the probe here reads
  the first.
- **Resolution.** Earlier splitters compared raw width and height against `--quality-filter-min-width` and
  `--quality-filter-min-height` (1280 and 720 by default), and only when `--quality-filter enable` was set, which
  also turned on blockiness filtering; it was disabled by default. When the width minimum is at least the height
  minimum, they map to `min_long_side` and `min_short_side`: a landscape source receives the same decision, but a
  portrait source they rejected for its width can pass here.
- **Motion.** The legacy global mean
  ([`check_if_small_motion`](../../../cosmos_curator/pipelines/video/filtering/motion/motion_vector_backend.py))
  also averages each pixel's vector length divided by `W + H`, but over other frames and blocks, so its thresholds
  are not known to give the same decisions here. The legacy pipeline samples a `target_fps` grid over a leading,
  frame-budgeted window of the clip (`motion_sampling_stop_ns`), whereas motion reads every display frame. Legacy motion
  extraction refuses a side under `_MIN_SIDE_RESOLUTION` (256 px). `MotionFilterStage` scores any clip without decoded
  motion data -1.0, including that refusal. Score-only mode keeps such a clip; filtering may discard it. The current
  motion filter has no size floor and records null when the stream is outside its domain or no eligible vectors
  remain. The legacy flow field holds one vector per pixel,
  written by `index_put_` with `accumulate=False`, which leaves undefined which of several writes to a pixel wins,
  so it keeps one vector from a bi-predicted block, on a stream the current filter scores null; it clamps block pixels
  outside the frame onto the edge rather than clipping them; and it keeps only 8x8, 16x16, 16x8, and 8x16 blocks.

## Limitations

- No rule for a one-frame index's undefined bit rate exists, so its decision can differ from an earlier splitter that
  substituted a rate.
- The FFprobe and packet-index implementations are not part of the contract. An upgrade that changes a reported
  duration, frame rate, size, or packet measurement can change decisions without changing the binding, so a table
  extended across such an upgrade can mix decisions.
- Decision parity with earlier splitters has not been measured on a reference set of sources.
