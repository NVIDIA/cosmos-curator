# Curator Next: Video Deduplication

`video-dedup` marks near-duplicate clips in the canonical clip table using
[SemDeDup](https://arxiv.org/abs/2303.09540) over the Cosmos-Embed1 vectors that
[video-embed](curator-next-video-embed.md) publishes. Clips are partitioned with spherical
[e-means](https://e-means.github.io/), and every clip is compared only with the clips of its own cluster. The result is
one nullable struct column; no rows are removed. Export or later recipes choose whether to filter on it.

```text
video-cut -> video-transcode -> video-embed -> video-dedup

clips.lance @ v, pinned
  -> register the dedup column; CPU tasks count each fragment's clips by embedding status
  -> split an exact-size uniform sample across fragments; Lance-take only those vectors
  -> one task (one GPU): spherical e-means on the sample -> unit centroids
  -> read clip_id, embedding status, and vector; normalize; assign each clip to its nearest centroid
  -> groupby(cluster): SemDeDup per cluster on one GPU per task; vectors dropped
  -> materialize narrow results, require exactly one per clip
  -> groupby(fragment): prepare column files on workers -> ONE Lance Update
```

The implementation lives in `cosmos_curator.next.recipes.video_dedup`. It replaces the Xenna `dedup` pipeline for the
Next video workstream without preserving that pipeline's parquet pruning tables or summary CSV. It shares neither code
nor contract with the robot-action [curation](curator-next-curation.md) recipe, whose dedup stage runs on fused
multi-modal vectors inside a wider selection leg.

## The rule

Within one cluster, clips are ordered farthest from the centroid first (`centroid_similarity` ascending), with `clip_id`
breaking ties. A clip is a duplicate exactly when its maximum cosine similarity to any **strictly earlier** clip of its
cluster exceeds `1 - eps`. Earlier clips that are themselves duplicates still count, as in the paper: on a chain
`a -> b -> c` where only adjacent pairs are near, `c` is dropped because of the dropped `b`. Restricting candidates to
survivors would be a greedy independent set and keep `c`; merging connected components would keep one clip per
component however wide it is. Farthest-first keeps each group's least prototypical clip, the paper's default.

Because the order depends only on the clustering, each clip's maximum (`nearest_similarity`) is independent of `eps`.
The verdict at any other threshold `e` is `nearest_similarity > float32(1 - e)`; no rerun is needed to explore
thresholds, and each run reports duplicate counts along a fixed ladder of `eps` values. The comparison is strict and in
float32, so a score equal to `float32(1 - eps)` is kept. Readers reproducing a verdict must cast the threshold to float32
as well, for example `nearest_similarity > numpy.float32(1 - e)`. A boundary score can lie above the float64 `1 - e`, as
`float32(0.99)` does, so a float64 comparison could mark it a duplicate.

Counting dropped clips is what keeps that score independent of `eps`, and it has a measurable cost: `eps` bounds a
dropped clip's similarity to some earlier clip, not to a kept one. On the benchmark below, 22% of the clips dropped at
`eps = 0.01` had no kept clip above 0.99, though 99% had one above 0.978, so kept clips cover the drops at about twice
`eps`. Survivor-only candidates would have dropped 9.7% fewer clips and made `eps` the cover radius, but the survivors
would depend on `eps`, so no single stored score could answer another threshold.

Similarities are float32 GEMMs with TF32 disabled, tiled over the lower triangle, so a cluster never materializes its
`n x n` matrix. The tile depends only on the cluster's row count, keeping a one-gigabyte similarity block; peak device
memory is the cluster's vectors plus about one block. Another blocking or GEMM library can sum each dot product in a
different order and move a cosine by float32 rounding. On the benchmark below, a CPU recomputation with OpenBLAS
differed from the GPU scores by at most 2.1e-6 and changed one verdict at the default `eps`.

## Clustering

Clusters are a computational partition: they bound each all-pairs comparison and carry no meaning across runs.
`k = ceil(claimed clips / clustering.mean_cluster_rows)`, 10,000 clips per cluster by default. Duplicates in different
clusters are never compared, the approximation SemDeDup accepts in exchange for near-linear cost; larger clusters find
more boundary pairs at quadratic cost. On the benchmark below, 1.5% of the clips with a near-duplicate at `eps = 0.01`
had it only in another cluster.

e-means ships in faiss 1.16.0 as `faiss.contrib.e_means`. Its GPU path runs through torch with Triton kernels and never
calls faiss's GPU code, so the `default` Pixi environment installs the `faiss-cpu` wheel from PyPI: conda-forge stops at
faiss 1.14.3, the `faiss-gpu` wheel targets CUDA 12, and `faiss-gpu-cuvs` pulls unnecessary cuVS/CUDA dependencies
alongside torch's `cuda-toolkit==13.2.1`. The default env already provides torch and Triton. The fit requests the Triton
kernels explicitly: e-means would otherwise pick its CuTe kernels for BF16 on H100/H200, which require
`nvidia-cutlass-dsl==4.7.1` exactly while vLLM pins 4.8.0 in the same environment, and it raises rather than fall back.

The fit trains on a uniform sample of exactly `min(claimed clips, clustering.fit_sample_rows)` clips (one million by
default), because one device must hold it; it is never empty while any clip is claimed. The run's opening count gives
each fragment's claimed clips, and the driver splits the sample across fragments with a multivariate hypergeometric draw
from `numpy.random.default_rng(seed)`, the split a uniform draw without replacement from the whole table makes, and each
fragment then chooses its share from `default_rng([seed, fragment_id])`, so the sample is the same however fragments are
scheduled. Only the drawn vectors are fetched, with Lance random access. The fit sorts the sample by row address,
normalizes it, and on a GPU converts it to BF16, which is lossless for Cosmos-Embed1's BF16 model outputs before
normalization. `k` is clamped to the sample size, and zero centroids are dropped; if members cancel so that none remains,
the first sampled clip serves as the only centroid.

Every clip is then assigned to its nearest final unit centroid rather than by e-means' last-pass labels, so the
partition does not depend on the device that trained it. A float32 GEMM ranks the centroids, but its rounding depends on
a row's position in its block, so rows whose best centroids lie within that rounding of each other (a margin derived
from the vector width) are re-ranked in float64. The winning cosine, which orders retention, is recomputed per row in
float64 and rounded. Identical vectors therefore share a cluster and a key however the read batched them, and fall to the
`clip_id` tie-break.

CPU fits are bitwise deterministic for a given seed and sample. GPU kernels accumulate with atomics, so repeated GPU fits
agree only to float rounding, which can move a clip lying on a cluster boundary between reruns. A synthetic check with
piles of mutual near-duplicates found no pile split across clusters and no centroid pair above 0.99 cosine, so the recipe
does not merge near-coincident centroids.

## Canonical column and identity

For the default `336p` embedding:

```text
dedup_cosmos_embed1_336p_v1: struct<
  duplicate:           bool not null     nearest_similarity > float32(1 - eps)
  nearest_similarity:  float32           max cosine to any earlier clip of its cluster; NULL for the first
  nearest_clip_id:     string            the clip attaining it; NULL with the similarity
  cluster_id:          int32 not null    e-means cluster, meaningful only within one run
  centroid_similarity: float32 not null  the retention-order key
>
```

Each video-embed variant has its own column, named after the embedding it deduplicates. Arrow field metadata records
owner `video-dedup` and the column as its field set; registration compares them exactly. A NULL struct means the run did
not claim the clip: its embedding is pending or failed, or the clip arrived after the run's snapshot. A duplicate's
`nearest_clip_id` may itself be a duplicate, so the pairs are evidence, not a transitive grouping.

Commits record `kind = video-dedup`, `field`, and `contract_digest`. The digest covers the input vector field and
video-embed's own contract digest, the clustering settings and sampling, assignment, retention order, and `eps`. Device,
batching, publication, and storage settings are execution tuning and are excluded.

## Input and snapshot

The recipe reads `input.clips_lance_uri`, defaulting to `<input.media_root>/lance`, at the version pinned after field
registration. It requires `clip_id` with video-transcode's field definition and video-embed's vector and metadata fields
with their exact owned definitions. A row is claimed when it has a `clip_id` and terminal `success` embedding metadata.
The run opens with CPU tasks that count each fragment's clips by embedding status, one predicate serving the counts, the
sample, and routing. A successful row produced under a different video-embed contract digest fails the run there, before
any vector is read, since vectors from two contracts would share one cosine space without a shared meaning. A successful
row without a finite, non-zero vector fails the run where it is read. Pending clips are counted and logged. Rows without
a `clip_id`, such as video-cut source outcomes, are outside the work set. `clip_id` must be unique within every cluster
and fragment; both are checked where the values are already in hand.

The [shared immutability assumptions](curator-next-checkpoint-recovery.md#assumptions-and-guarantees) apply: existing
input values and fragment layouts do not change. Producers may append fragments during a run; they stay unclaimed until
the next run.

## Publication and reruns

A verdict depends on every clip it was compared with, so each run recomputes every result and writes **every row with a
`clip_id`**: claimed clips get results and the rest NULL. A rerun therefore never leaves a verdict computed against an
earlier population, and NULL always means "the latest run did not claim this clip". Adding the column on the first run is
a separate metadata-only schema commit; results become visible only in the one `Update` commit that follows.

Publication reuses the shared enrichment publisher's preparation and commit primitives over whole fragments
(`enrichment.execution.prepare_selected_fragments`, `commit.prepare_fragment`, and `commit.commit_fragments`): workers
validate exact coverage of each fragment's non-null `clip_id` values and every result before preparing column files, and
the driver verifies the inputs are unchanged. A concurrent writer of other columns, such as video-caption, makes only
its fragments stale; they are rebuilt from the materialized results against the latest version without repeating the
deduplication. An ambiguous commit response resolves through the run's receipt. The recipe does not use enrichment's
pending selection, Ray checkpoints, or recovery workspace, so the bindings carry an empty staging root.

There is no cross-run recovery. A failure anywhere before the commit publishes nothing and the run is repeated from the
start; deduplication is cheap next to embedding, which is the cost recovery protects elsewhere. One writer may own each
dedup column at a time. Concurrent appends and disjoint column writers are supported as above.

## Execution and resources

`execution.device: cuda` (the default) gives the fit task and each dedup task one whole GPU in the `default` Pixi
environment; `cpu` runs the same code without GPUs for small runs and CI. Counting, sampling, routing, and fragment
preparation are CPU tasks. The routing pass reads only `clip_id`, the vector, and the embedding status subfield. Routed
rows carry the unit vector through one shuffle keyed by cluster; clips the run does not claim are keyed by their
fragment instead, so the table is read once and no group gathers every unclaimed clip. A dedup task holds one shuffle
partition, about 250,000 clips (roughly 750 MiB of 768-d vectors), in host memory and scores its clusters one at a time;
a cluster's vectors plus one similarity block must fit on one GPU. Results are narrow and stay in the object store until
publication.

Assignment is a float32 GEMM against all centroids on CPU tasks, `rows x k x d` multiply-adds: about 7.7e14 at 100M
768-d clips and `k = 10,000`, spread over the cluster's CPUs. The per-cluster GEMMs total `d x sum(cluster_rows^2) / 2`
multiply-adds, about 3.8e14 at the same scale with balanced clusters, on GPUs. On an RTX 3500 Ada laptop GPU, e-means
trained 1M x 768 BF16 vectors into 1,000 clusters in 0.6 s after kernel compilation.

The run summary's `phase_seconds` times the `count`, `fit` (with its sample), `dedup` (through the result counts), and
`publication` phases; a phase that did not run, such as the fit when nothing is claimed, is null. Its
`processing_stats` cover the deduplication plan, from the read through the per-cluster dedup; see
[reading execution statistics](ray-data.md#reading-execution-statistics). On GPUs the dedup tasks report as their own
`MapBatches(dedup_group)` operator. On CPU, Ray fuses the dedup function into the shuffle's reduce,
`HashShuffleReduce(...)->MapBatches(dedup_group)`, whose task time then includes it. The fit is one Ray task outside
that plan, so only its phase covers it.

## Configuration

```yaml
schema_version: 1
kind: video-dedup
input:
  media_root: s3://example-bucket/curated/videos
embedding:
  variant: 336p
dedup:
  eps: 0.01
```

`cosmos-curator pipeline schema video-dedup` describes the available settings and their defaults. The generic
validate/render/schema/run commands use the same strict resolver. Run on managed Ray through the usual entry:

```bash
cosmos-curator slurm ray submit CLUSTER_CONFIG -- pixi run --as-is run-pipeline RECIPE_CONFIG
```

## Validation and limits

CPU unit tests cover config resolution, the result contract and validation, the retention rule against a brute-force
reference at several tile sizes (chains, components, ties, the strict threshold), sampling and assignment determinism, a
CPU e-means fit, and each Ray Data transform on real Lance tables. CPU integration tests run `run_config` on a local Ray
cluster: one survivor per near-duplicate group with and without sampling, NULL for unclaimed clips, untouched inputs,
deterministic reruns, appended clips, a table with nothing claimed, a concurrent caption-style writer, and the run
summary's phase timings and dedup statistics. GPU tests compare the CUDA kernel with the CPU one, check the BF16 e-means
fit, and run the recipe on one GPU.

A benchmark ran the default configuration on 647,093 fixed-stride 10-second clips from 22,067 videos, on one node with
four GB300 GPUs. The fit used every clip, all 65 clusters stayed live (4,833 to 30,238 clips), and the column
registration and result commits landed 45 seconds apart. At `eps = 0.01` the run marked 110,525 clips (17%) as
duplicates. Read-only checks against the published table found:

- A float32 CPU recomputation of every verdict matched the GPU run, except one score within rounding of the threshold.
- Exact nearest neighbours of 10,000 sampled clips over the whole table measure what the clustering misses. 22.9% of
  clips have a near-duplicate above 0.99 somewhere, and 1.5% of those have none in their own cluster, about 2,200
  clips. The share grows with `eps`, to 4.4% at 0.1, where larger clusters would recover more.
- 96% of the duplicates matched an earlier clip of the same video, 36% the adjacent window. The 4,022 cross-video
  duplicates spread over 2,672 video pairs. The biggest pairs look like re-uploads: one pair holds 113 duplicates, and
  the shorter of its two videos has 114 clips.

These checks do not establish throughput at corpus scale or managed Slurm worker churn. Choosing `eps` for real data (by
inspecting pairs near the threshold), persisting centroids for incremental runs, and a BF16 tensor-core similarity path
remain follow-up work.
