# Video task annotation

This pipeline uses its result settings, prompt, parser, and persisted contract
to publish one annotation per transcoded clip. Selection derives a verdict from the
stored annotation without changing it.

See the [design](../../../../docs/curator/design/curator-next-video-task-annotate.md)
for the schema, settings, and selection rules.

## Run it

```bash
pixi run --as-is model-download --models qwen3_vl_32b
cosmos-curator pipeline template video-task-annotate > annotate.yaml  # set input.media_root to the transcode run's media root
cosmos-curator pipeline render annotate.yaml --set execution.max_fragments=1
pixi run --as-is run-pipeline annotate.yaml --set execution.max_fragments=1
```

`cosmos-curator pipeline schema video-task-annotate` documents the available settings.
