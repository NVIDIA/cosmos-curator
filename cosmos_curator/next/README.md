# Curator Next

Curator Next is the starting point for new physical AI data curation workflows. It combines
maintained reference recipes with a shared toolkit, using Ray Data for execution and Lance for canonical tabular outputs.

Explore the [recipes](recipes/) and use `cosmos-curator pipeline --help` for config tooling. The
[pipeline kind registry](../pipelines/builtin_pipeline_kinds.py) lists the recipes exposed through the generic CLI,
alongside explicitly marked legacy entries.

`cosmos_curator.next` is an incubation namespace: schemas, identities, configs, and import paths can change without a
backward-compatibility guarantee. Once components are proven across workflows, they graduate into namespaces named for
durable responsibilities through an explicit transition plan.

Coding agents and contributors starting a new recipe should first read the
[Curator Next agent guidelines](AGENTS.md). They cover shared component adoption, recipe contracts, and managed Ray
qualification criteria.

For checkpointed enrichment, start with the
[adoption example](../../docs/curator/design/curator-next-checkpoint-recovery.md#adopting-enrichment-publication).
`video_embed` demonstrates independent row processing; `video_transcode` demonstrates source grouping and durable payload
writes. For checkpointed appends to a producer-owned table, start with
[append publication](../../docs/curator/design/curator-next-checkpoint-recovery.md#adopting-append-publication), which
`video_cut` demonstrates. The shared [`enrichment`](enrichment/__init__.py) and [`append`](append/__init__.py) packages
own the run sequence, checkpoint scopes, publication, and recovery proof, while each recipe's Ray processing graph
remains explicit.

For vLLM inference, use the [shared inference transform](inference/README.md).
Recipes supply their model settings and request/result hooks while the shared
builder owns Ray processor construction and compatibility handling.

For a Ray Data step that fetches whole objects, use [`MediaFetch`](media/fetch.py).
It adds encoded bytes to each input row and bounds concurrent reads by the workers' I/O slots.
The [usage example](../../docs/curator/design/ray-data.md#large-source-downloads-and-curator_io) shows how to bind a
source descriptor and tune concurrency.

Within one worker, [`MediaObjectReader`](utils/media_reader.py) supports capped and verified byte reads and
worker-local file staging. Both access paths share failure classification, retries, and transport statistics.
Recipes choose which failures become terminal results.

For persistent MCAP measurement-time indexes, [mcap-index](recipes/mcap_index/README.md) combines the experimental
sensor library with shared append publication and recovery.

See [Cosmos Curator Next](../../docs/curator/design/curator-next.md) for the design direction.
