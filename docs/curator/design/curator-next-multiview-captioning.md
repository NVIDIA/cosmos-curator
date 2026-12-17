# Shared boundaries for multi-view captioning

[`multimodal-multiview-caption`](../../../cosmos_curator/next/recipes/multimodal_multiview_caption/README.md) produces
one joint caption from ordered, separately labeled videos sharing a source-established time reference. Its README
owns exact configuration, request/result contracts, failures, recovery and validated limits.

## Ownership

| Boundary | Owner |
|---|---|
| Canonical episode identity, source clocks, media/index bindings and scoped sampled RGB access | `multimodal_split/episode_input.py`, `episode_views.py` and the sensor/index primitives |
| Single-camera captions with optional Ego context | `multimodal-caption` |
| Multi-view cadence, geometry, encoding, processor accounting and runtime settings | Dedicated recipe's model adapter |
| Ordered camera headers/videos, shared-time text, instruction and source-bound terminal results | Dedicated recipe's request/result contract |
| Model execution | Shared Ray/vLLM transform |
| Durable progress, recovery and atomic publication | Shared enrichment |

The dedicated recipe avoids coupling joint-video defaults and result policy to single-camera/Ego configuration.
It shares source preparation and execution/publication infrastructure directly, with independent config, bindings,
template and entry point. A common Lance input table does not require one recipe runtime.

## Source preparation contract

Preparation resolves exact ordered cameras, validates media and timing identities, converts declared clocks and
samples a common half-open interval. Source provenance must establish simultaneity; reset playback timestamps,
matching frame numbers or equal clock labels alone do not do so. Requested ticks, native/mapped observations and
residuals remain distinct. Frames are borrowed within decoder scope; consumers copy retained pixels before advancing.
A later camera failure cannot produce partial joint success.

The source layer chooses neither model nor prompt and owns no publication. The model adapter consumes its RGB
samples and sampling evidence. Single-camera/Ego captioning uses the same model-neutral source preparation.
