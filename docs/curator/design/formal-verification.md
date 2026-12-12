# Formal Verification for an Agentic Cosmos Curator

> Start with Hypothesis on pure kernels, then adopt Quint for append recovery and upcoming protocol extensions; add
> raw TLA+/TLC or Lean 4 only when a concrete verification gap justifies the toolchain.

## Thesis

[Cosmos Curator Next](curator-next.md) is increasingly authored, coordinated, and performance-tuned
([speed-of-light](speed-of-light.md)) by coding agents. Generating Python is cheap; confidence that refactors and
optimizations preserve data is scarce. When an agent writes both an implementation and its tests, subtle crash-timing,
concurrency, or boundary bugs missing from the code are usually missing from the tests too—and prose design docs drift
across refactors.

Formal checks only earn their keep here under two rules:

1. **Tether specs to Python in CI.** Run property tests on pure kernels and validate observed storage/Lance traces
   against protocol models. A check covers only the transitions it models and the executions it observes.
2. **Protect both the contract and the check.** Removing a crash transition, bypassing a trace observer, or skipping a
   CI job hides defects just as easily as weakening an invariant.

Scope formal work to the ~2–5% load-bearing core (shared recovery/publication protocols and pure mathematical kernels)
where subtle bugs cause silent data corruption across recipes.

## Tooling Ladder

Adopt verification tools in order of leverage-to-friction: **Hypothesis → Quint → optional TLA+/TLC or Lean 4**.

| Problem Class | Start With | Escalate Only If Triggered | CI Tether to Python |
| --- | --- | --- | --- |
| Pure kernels (filters, gates, spans, fairness, sharding, sensors) | **Hypothesis** | **Lean 4** (compiled oracle for high-risk numerical/GPU kernels) | Property tests in `unit_tests`; optional differential tests vs. Lean oracle |
| Crash-recovery and concurrent Lance protocols | **Quint** | **TLA+ / TLC** (exhaustive BFS / fairness liveness) or **Lean 4** (unbounded proof) | Validate observed storage and Lance traces against the Quint model |
| Protocol design-ahead (before Python) | **Quint** | **TLA+ / TLC** | Spec checked clean before implementation, then trace-checked |
| Ray Data, Lance/Arrow C++, FFmpeg, PyTorch/vLLM | **Do not formalize** | Axiomatize boundaries | Fresh-cluster Ray tests, Managed Ray & storage qualification |

- **Hypothesis** needs no new language runtime: add it to `[feature.dev]` in [`pixi.toml`](../../../pixi.toml)
  (excluded from runtime and distributable images) and run inside existing `unit_tests`.
- **Quint** is the single protocol specification language: `quint run` gives fast randomized simulation for local agent
  loops, `quint test` runs deterministic scenarios/traces, and `quint verify` performs bounded symbolic checking via
  Apalache/Z3. Always record the checker mode, step bounds, and enabled faults with results.
- **TLA+/TLC and Lean 4 wait for a concrete trigger.** Quint compiles to TLA+ if we later need TLC's exhaustive BFS or
  fairness-based liveness checks. Adopt Lean 4 only for a proven cross-implementation oracle (such as tiled float32/GPU
  `semdedup` or exact rational/half-even rounding across `spans.py` and `clocks.py`) or an unbounded proof once a shared
  protocol stops churning.

## Verification Surface Map

### Tier 1 — Shared Checkpointing, Publication, and Recovery (Quint)

**Sources:** [checkpoint-recovery design](curator-next-checkpoint-recovery.md#assumptions-and-guarantees),
[`RecoveryWorkspace`](../../../cosmos_curator/next/core/recovery_workspace.py),
[`append/attempts.py`](../../../cosmos_curator/next/append/attempts.py),
[`append/inputs.py`](../../../cosmos_curator/next/append/inputs.py),
[`append/commit.py`](../../../cosmos_curator/next/append/commit.py),
[`enrichment/attempts.py`](../../../cosmos_curator/next/enrichment/attempts.py),
[`enrichment/inputs.py`](../../../cosmos_curator/next/enrichment/inputs.py),
[`enrichment/commit.py`](../../../cosmos_curator/next/enrichment/commit.py).

Model the documented ownership contract: one active append producer per table and one active enricher per output field
group, each owning its fixed workspace, with concurrent disjoint column updates and nullable-column additions.

**Properties to check** (full semantics live in the checkpoint-recovery doc):

- **Atomic publication:** Readers see the frozen selection's results in one commit or not at all. A recovered append
  must match a clean publication of the same staged results, with no missing or extra copies of any expanded row.
  Publication preserves disjoint writes and nullable-column additions.
- **Retuning invariance:** Changing `max_items`, `max_fragments`, or `rows_per_checkpoint` never alters a saved
  selection's membership.
- **Setup and cleanup ordering:** `selection.arrow` is durable before `workspace.json`; cleanup deletes the manifest
  before sweeping the prefix; completion markers skip processing, never publication validation.
- **Commit evidence:** Live retries check staged file identities (append) or a receipt and matching input/result file
  layouts (enrichment). A fresh driver can verify publication from current rows without history. Cached validation
  assumes immutable file contents; a change to a covered file identity or layout invalidates that proof.
- **Bounded recovery:** After the last fault or commit conflict, check that scheduled retries with processing available
  publish a valid selection and clear its workspace within the stated step bound. Incompatible or partially published
  workspaces fail recovery and stay intact.

**Design-ahead targets** (from [checkpoint-recovery](curator-next-checkpoint-recovery.md#expansion-across-curator-next)
and [sharding](curator-next-sharding.md)—model in Quint before coding):

1. Row-level selection within fragments (`embeddings`, `robot-action-caption`).
2. Multiple field sets in one atomic commit (`multimodal-embedding`).
3. Per-fragment upstream readiness checks.
4. Composing [`ShardConfig`](../../../cosmos_curator/next/core/sharding.py) with shared recovery workspaces without
   gaps, overlaps, or workspace collisions.

### Tier 2 — Pure Algorithmic and Mathematical Kernels (Hypothesis First)

Target pure functions only, not media, cluster, or GPU entry points:

| Surface | Modules / Design | Core Invariants |
| --- | --- | --- |
| **Frame-filter decisions & source gates** | [`filters/decision.py`](../../../cosmos_curator/next/filters/decision.py), [`filters/gates.py`](../../../cosmos_curator/next/filters/gates.py), [filters design](curator-next-filters.md) | Early-exit and `evaluate_all=True` agree on final verdict and first rejecting filter across `all_pass` (including zero deciding filters), `any_pass`, and `at_least(k)` (`decide` + `should_evaluate`); gates enforce strict bounds, orientation-invariant sides, half-even FPS rounding, and declaration-order precedence. |
| **Integer-timeline spans & clip grids** | [`media/spans.py`](../../../cosmos_curator/next/media/spans.py), [`multimodal_split/grids.py`](../../../cosmos_curator/next/recipes/multimodal_split/grids.py) | Non-empty half-open `[start_ns, end_ns)` spans, `ROUND_HALF_EVEN` stability, exact coverage/overlap/tail bounds, and translation invariance. |
| **SemDeDup retention rule** | [`curation/dedup.py`](../../../cosmos_curator/next/recipes/curation/dedup.py), [`video_dedup/semdedup.py`](../../../cosmos_curator/next/recipes/video_dedup/semdedup.py), [curation design](curator-next-curation.md) | Input-order invariance via total tie-break order; tiled lower-triangular GEMM matches the all-earlier-rows rule within float32 margin; monotonicity in `eps`. |
| **Fairness & quota allocation** | [`curation/fairness.py`](../../../cosmos_curator/next/recipes/curation/fairness.py), [curation design](curator-next-curation.md) | Order-invariant, idempotent, direct (non-transitive) greedy leader assignment in `merge_labels`; budget conservation; survivor-count bounds; non-interference from locality clusters. |
| **Work sharding** | [`core/sharding.py`](../../../cosmos_curator/next/core/sharding.py), [sharding design](curator-next-sharding.md) | Pairwise disjoint, complete partition for all `count >= 1`, independent of job topology. |
| **Composable sensors** | [`sensors/clocks.py`](../../../cosmos_curator/sensors/clocks.py), [`sensors/containers/mp4/decode_plan.py`](../../../cosmos_curator/sensors/containers/mp4/decode_plan.py), [`sensors/data_integrity/evaluation.py`](../../../cosmos_curator/sensors/data_integrity/evaluation.py), `cosmos_curator/sensors/sampling/` | Monotonic half-even clock mapping, sampling window bounds, MP4 keyframe dependency closure, and deterministic integrity evaluation. |

### Tier 3 — Out of Scope (Axiomatize and Qualify)

Do not formalize Python, Ray Data, Lance/Arrow C++, FFmpeg/NVDEC, or PyTorch/vLLM. State and qualify boundary
assumptions instead:

- **Workspace storage:** Atomic `write_if_absent`, immediate cross-client visibility (botocore creates/deletes reflected
  by PyArrow `S3FileSystem.get_file_info` in `RecoveryWorkspace.load`), non-404 errors never collapsing into
  `FileType.NotFound` (which authorizes `load_or_clear` to sweep the prefix), and complete removal when `remove_prefix`
  succeeds. Local fresh-cluster tests ([`append/fresh_cluster.py`](../../../tests/cosmos_curator/next/append/fresh_cluster.py),
  [`enrichment/fresh_cluster.py`](../../../tests/cosmos_curator/next/enrichment/fresh_cluster.py)) cannot prove S3
  semantics; qualify real object stores on a disposable prefix using production clients and a fresh driver.
- **Lance, Ray Data, and deployment:** Atomic versioned `Append`/`Update` commits (with possible lost responses and
  separate history pruning), at-least-once Ray execution with two-phase file checkpoints, and caller-enforced input
  immutability.

## Staged Adoption Roadmap

### Phase 0 — Hypothesis on Pure Kernels (1–2 days, Python-only)

- Start with `filters/decision.py` + `filters/gates.py`, `media/spans.py`, and `curation/fairness.py`.
- Exclude the dev-only property-test modules from GPU and integration test collection.
- **Done when:** Property tests run fast and deterministically in `pixi run unit-test` and reject injected decision and
  boundary bugs. Both runtime suites pass `--collect-only` without Hypothesis.

### Phase 1 — Quint Pilot on Append Recovery (1–2 days)

- Model single-producer append recovery with concurrent enrichment, crashes, and lost commit responses in Quint.
- Observe real local storage operations and Lance commits separately from the responses Python receives. Check those
  traces against the model in a pinned, path-filtered CI job; missing traces or inconclusive checks fail the job.
- **Done when:** The checker accepts interrupted setup and a retry that recognizes a committed append after a lost
  response and an intervening disjoint enrichment. It rejects both `workspace.json` written before `selection.arrow`
  and a retry that appends the same rows again.

### Phase 2 — Design-Ahead Extensions, Expanded Tether, and Governance

- Model the next Tier 1 extension in Quint before writing Python.
- Reuse the boundary observer across append and
  [enrichment](../../../tests/cosmos_curator/next/enrichment/conformance.py) recovery tests.
- Before making verification a merge gate, require owner approval for changes to the specs, checker, observer, and CI
  configuration that defines or invokes the job. When verification is required, a missing result must block the merge.

### Phase 3 — Optional Escalation and Perf Loops (Only If Triggered)

- Escalate to **TLA+/TLC** only if exhaustive BFS or fairness-based liveness checking is needed; escalate to **Lean 4**
  only for a proven high-risk differential oracle or an unbounded proof of a settled protocol (enforcing zero `sorry`
  and an audited axiom allowlist).
- Pair Hypothesis and Quint trace checks with throughput benchmarks in autonomous tuning loops.

## Non-Goals

- **Do not verify the whole repo.** Keep formalization to the small, high-leverage core.
- **Do not add toolchains early.** Earn Quint after Hypothesis, and TLC/Lean 4 only on a concrete gap.
- **Do not keep uncoupled specs.** Delete models that lack a CI tether or active design-first gate.
- **Do not formalize churning [incubation](curator-next.md#incubation) code** or treat model checks as a substitute
  for fresh-cluster Ray recovery, Managed Ray qualification, or object-store qualification.
