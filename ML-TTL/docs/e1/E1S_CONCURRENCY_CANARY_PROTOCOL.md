# E1s Real-Workflow Concurrency Canary Protocol

E1s tests whether contention among overlapping Agent workflows amplifies the
physical value of the frozen contextual TTL policy. It does not modify the
frozen policy or use synthetic pressure requests.

## Research question

Does gated contextual TTL gain more throughput at workflow concurrency four
than it gains when the same six workflows run serially, relative to the frozen
per-tool value baseline?

## Frozen design

- One Qwen3-8B model on one RTX 4090.
- The six E1q/E1r diagnostic workflows and their frozen TTL actions.
- Arms: per-tool value, raw conditional, and gated conditional.
- Workflow concurrency: 1, 2, and 4.
- Three cyclic repeats, totaling 27 sessions and 162 workflow runs.
- Each session processes the same six workflows; workflow and arm order rotate.
- `max_num_seqs=4`, 256 GPU KV blocks, CPU offload disabled.
- Per-Agent load-to-tool handoff remains immediate.

## Primary signal

The primary interaction is:

```text
gated throughput gain at concurrency 4
- gated throughput gain at concurrency 1
```

An exploratory amplification signal requires all of the following:

- gated throughput gain at concurrency 4 is at least 1%;
- the primary interaction is at least +0.5 percentage points;
- gated computed continuation tokens do not exceed per-tool at concurrency 4;
- gated p95 workflow JCT is no more than 2% above per-tool at concurrency 4;
- every runtime-integrity check passes.

## Claim boundary

This mechanism-selected canary can decide whether a fresh, larger online-load
experiment is warranted. It cannot establish policy superiority, population
prevalence, or production generalization.

## v2 accounting amendment

The v1 canary incorrectly required every arrival-claimed block to be released
at admission. Under real concurrency, a claim can reach its frozen 1000 ms
deadline while the continuation waits in the scheduler. Those blocks are
removed by normal TTL expiry before admission and therefore cannot appear in
the admission-release count.

The v2 integrity check requires `0 <= released <= claimed` for every request
and still requires zero active protections after the run. Workflows, policies,
performance thresholds, cache geometry, and repeats are unchanged. The v1 raw
result remains preserved as a HOLD.
