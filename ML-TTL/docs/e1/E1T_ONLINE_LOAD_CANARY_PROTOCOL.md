# E1t Prospective Open-Loop Load Canary Protocol

## Research question

Do frozen contextual continuation TTL actions improve completed-workflow
throughput under open-loop multi-workflow arrivals on new physical workflows,
relative to the frozen per-tool TTL baseline?

## Population and separation

- Fifteen workflows are selected by a frozen SHA-256 rule from the E1n
  selection-conflict population.
- All twenty E1p workflows, including the six E1s diagnostic workflows, are
  excluded before selection.
- Selection is stratified over join/race/screen topology and frozen gate action.
- No E1t physical outcome is used for workflow selection or TTL construction.

The sample is prospective for physical execution and enriched for policy
disagreement. It does not estimate the natural prevalence-weighted workload.

## Arms

- `unprotected_lru`: TTL zero; native vLLM prefix-cache LRU remains enabled.
- `per_tool_value`: frozen per-tool ECDF/value TTL.
- `raw_conditional`: frozen contextual ML TTL.
- `gated_conditional`: frozen contextual TTL with the E1n harm-gate fallback.

## Load process

- One Qwen3-8B model on one RTX 4090.
- 256 configured GPU KV blocks, `max_num_seqs=4`, and no CPU offload.
- Moderate load: one workflow every 300 ms.
- High load: one workflow every 150 ms.
- Arrival targets are scheduled independently of prior workflow completion.
- Three cyclic repeats balance arm, load, and workflow order.
- Twenty-four sessions and 360 workflow executions are expected.
- Real local search operations create the tool-duration variation.

## Primary signal

The primary comparison is raw contextual versus per-tool TTL at high load. An
exploratory prospective signal requires:

- at least 1% completed-workflow throughput gain;
- no increase in computed continuation tokens;
- no more than 2% p95 workflow-JCT increase;
- every runtime-integrity check to pass.

Per-tool versus unprotected LRU attributes the value of TTL protection. Gated
versus raw contextual TTL diagnoses whether the existing offline harm gate
transfers under concurrent online load.

## Integrity and claim boundary

- All sessions must contain the same fifteen frozen prospective workflows.
- Previously measured physical workflows must remain excluded.
- Tool results must reproduce, load-to-tool handoff must remain immediate, and
  the p95 open-loop arrival lag must stay within 25 ms.
- Arrival-claim release must be bounded by claimed blocks, and final active
  protections must be zero.
- The canary can justify a larger prospective validation or load-aware gate
  development. It cannot establish population prevalence, statistical
  superiority, multi-model generalization, or production SLO safety.

## V2 balanced replication amendment

V1 used three repeats for four arms. The load-level aggregate passed its frozen
canary gates, but a single load level could not place every arm in every
execution position. V2 increases the repeat count to eight so that each arm
occupies each position twice at both load levels. Workflows, arrival intervals,
TTL actions, model, cache geometry, runtime, metrics, and performance thresholds
remain unchanged. V1 artifacts are frozen as inputs and remain immutable.
