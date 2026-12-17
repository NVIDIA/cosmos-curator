# Multimodal captioning

Generate one caption from one selected camera per indexed episode, optionally including recorded Ego-trajectory
context. Use episodes produced by [`multimodal-split`](../multimodal_split/README.md). For transcoded clip tables, use
[`video-caption`](../../../../docs/curator/design/curator-next-video-captioning.md).

## Prerequisites

Prepare record schema 6 / media contract 10 episodes using the
[split recipe](../multimodal_split/README.md). Recorded media and indexes must be accessible to workers.
Run in the prepared `default` runtime with selected model weights under `/config/models/<model_id>`
on inference workers. Workers do not download model assets.
See the [model requirements](../../../../docs/curator/design/multimodal-av-captioning.md#public-configuration).

## Choose a mode

| Mode | Selection | Models | Result field and example |
|---|---|---|---|
| Single-camera | `context.camera_key`, `variant: video_only` | `qwen3_8_27b_fp8`, `qwen3_8_27b`, `cosmos3_nano`, `cosmos3_super` | `caption_video_only_<key>_<model>_v1`; [front view](../../../../examples/multimodal-multicamera-front-caption.yaml) |
| Single-camera with Ego context | `context.camera_key`, one of the three Ego variants | Same models | `caption_<context>_<key>_<model>_v1`; [Ego configuration](../../../../docs/curator/design/multimodal-av-captioning.md#public-configuration) |

Each field has a `_metadata` sibling. Here `key` means the effective result key;
the front/side YAML examples enable camera-key tagging.

An episode table can contain multiple cameras. Run separate `multimodal-caption` configurations for additional
cameras or context variants.

## Single-camera captioning

Start with the [front-view example](../../../../examples/multimodal-multicamera-front-caption.yaml),
[side-view example](../../../../examples/multimodal-multicamera-side-caption.yaml), or
[rear-view example with Ego context](../../../../examples/multimodal-multicamera-rear-ego-caption.yaml).
Ego variants add recorded vehicle-motion context to one camera's video; they do
not supply camera extrinsics or establish image directions. The
[contract reference](../../../../docs/curator/design/multimodal-av-captioning.md)
explains the three Ego representations and custom prompts.

## Run

Run the chosen configuration from the repository root inside the prepared runtime, with data and config paths
accessible to its workers. For example:

```bash
pixi run --as-is -e default run-pipeline examples/multimodal-multicamera-front-caption.yaml
```

For a single-camera or Ego run, save the chosen configuration and pass its path to the same `run-pipeline` command.

## Resume and reuse

Rerun the same configuration to resume checkpoints or reuse completed results.
Shared enrichment filters checkpointed episodes before preparation and publishes
each caption/metadata pair atomically, preserving one visible result per episode.
Identity includes the selected camera, prompt, clocks, model
settings and source bindings. Changed result-defining settings require a new
result key; published-result reuse remains compatible.

Empty input performs no media or inference work. The [AV result contract](../../../../docs/curator/design/multimodal-av-captioning.md#result-contract)
defines metadata and the single-camera/Ego failure policy.

## Joint multi-view captions

For one joint caption combining synchronized camera videos, use the separate
[`multimodal-multiview-caption`](../multimodal_multiview_caption/README.md) recipe. It currently supports `video_only`
with `qwen3_8_27b_fp8` and has its own configuration, result contract and recovery namespace.
