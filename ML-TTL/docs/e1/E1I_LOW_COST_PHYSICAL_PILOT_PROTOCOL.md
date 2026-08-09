# E1i-1 Low-Cost Physical Performance Pilot

## Historical scope and supersession

This file records the frozen E1i-1 conditional-TTL pilot and its historical
futility decision. It does not govern the current ACCL system experiment. The
current checkpoint in `ACCL_RESEARCH_HANDOFF_20260731.md` supersedes its
computed-token gate: computed-token direction is descriptive, and added compute
is unacceptable only when a preregistered GPU-hours, energy, or
compute-amplification budget is exceeded. Historical E1i artifacts and their
original interpretation remain unchanged.

## Question

Under one Qwen3-8B instance on an RTX 4090, does the frozen conditional TTL action retain enough continuation KV to reduce semantic workflow completion time relative to the frozen per-tool ECDF action under concurrent cache pressure?

## Frozen design

- Population: E1h holdout workflows after excluding the six E1i-0 canary templates.
- Sampling: one template from each `workflow_type x value_profile` stratum, selected by the minimum SHA-256 digest of `2026073016:workflow_id`.
- Workload: nine templates, three policies, two order-reversed repeats, 54 physical trials.
- Policies: unprotected LRU, per-tool value-aware ECDF, conditional value-aware TTL.
- TTL action: the exact E1h output in `{0, 10, 20, 40}` ms.
- Capacity: 256 configured 16-token GPU blocks, a 128-block policy budget, and 223 blocks of concurrent pressure prompts.
- Tool execution: the frozen local `rg` corpus and target selection from E1h.
- CPU offload: disabled.

## Workflow timing

All three parent turns complete before the tool phase. Local searches and four GPU pressure requests then start concurrently. A screen continuation is submitted when its own search returns a match. A race continuation uses the winner produced by the frozen E1h natural execution and is submitted when that agent's newly executed local search finishes. This keeps the paired control path fixed while preserving a real tool duration in every trial. Join continuations are submitted after all searches complete and the frozen quorum is satisfied.

Semantic JCT starts before parent submission. It ends when all required screen/join continuations finish, or when the winning race continuation finishes. Remaining race searches and pressure requests are awaited only for trial cleanup and are recorded separately.

## Endpoints and pairing

The primary exploratory endpoint is paired semantic JCT for conditional TTL versus per-tool ECDF. Each pair shares a workflow template and repeat. The 90% interval uses a workflow-template cluster bootstrap. Secondary endpoints are computed continuation tokens, continuation TTFT, queue wait, p95 JCT, and effective workflows per second.

## Futility decision

For this historical E1i-1 pilot, advancement required all mechanism-integrity checks, a positive mean paired JCT gain, an optimistic 90% bound reaching 1%, a non-increasing computed-token outcome, and conditional p95 JCT at most 1.05 times the per-tool value. This rule is retained solely to interpret the completed E1i-1 artifact. It must not be applied to current ACCL development or prospective experiments.

Physical registration may omit an incomplete or non-cacheable tail block. The integrity gate therefore requires observed registration to stay at or below the planned full-block count with no more than one-block shortfall per selected object.

When both value-aware policies improve mean JCT over LRU while the conditional increment misses its gates, retain value-aware TTL as the mechanism contribution and mark conditional refinement unresolved. Integrity failure triggers diagnosis before any performance interpretation.
