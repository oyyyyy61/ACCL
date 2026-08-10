# P4ae Five-Arm Confirmatory GPU Protocol

## 1. Research Question

Under real GPU KV-cache pressure, can ACCL use online workflow criticality to
spend bounded recomputation on low-value continuations, protect high-value
continuation KV, and improve failure-inclusive mean/P95 JCT, throughput, and
SLO goodput relative to matched retention and scheduling baselines?

P4ae freezes the v5 victim ranking and the one-lease/128-block adaptive
headroom budget. It evaluates how the existing mechanism translates into
end-to-end system utility. Computed-token direction is descriptive. Resource
cost becomes unacceptable only when a preregistered GPU-time, energy, or
compute-amplification budget is exceeded.

## 2. Five Arms

| Role | Runtime arm | Frozen difference |
|---|---|---|
| ACCL-online | `accl-v5-adaptive-headroom-c768` | Online search-only criticality signal, v5 ranking, bounded headroom |
| Static-DAG | `accl-v5-static-dag-c768` | Same v5 policy and headroom; each unresolved four-way frontier branch receives a frozen `1/4` topology prior |
| Capacity-matched blind | `accl-v5-adaptive-headroom-criticality-capacity-matched-c768` | Same trigger and release-capacity band; victim selection ignores criticality |
| Adaptive Continuum | `continuum-v6-adaptive-c768` | Paper-derived adaptive-TTL reproduction with frozen calibration |
| Leases-off | `leases-off-vllm-equivalent` | Same instrumented scheduler and telemetry; TTL, hard lease, admission action, arrival claim, and program priority are disabled |

The primary treatment contrast is ACCL-online versus capacity-matched blind.
ACCL-online versus Static-DAG isolates the contribution of runtime criticality.
Adaptive Continuum and leases-off provide external policy and framework-level
references. The leases-off label remains `vLLM-equivalent` until a small stock
vLLM parity canary confirms endpoint parity.

## 3. Workload And Schedule

- Profile: `p4ae-heldout-six-workflow-five-arm-v1-c512`.
- Model/runtime: Qwen3-8B, one RTX 4090, 512 configured KV blocks and 511
  runtime-usable blocks.
- Workflows: six new four-way ODR tasks backed by 24 immutable local evidence
  documents.
- DAG: brief -> supervisor -> four parallel researchers -> top-1 continuation
  -> supervisor fan-in -> long report.
- Arrivals: open loop at 0, 25, 29, 33, 37, and 41 seconds.
- Repeats: Q1-Q5 cyclic order, 25 fresh-server cells. Every arm occupies each
  ordinal position once.
- Sample size: 30 workflows per arm, 150 workflow observations in the complete
  matrix.

All arms use the same task order, evidence snapshot, model seed, generation
caps, supervisor fanout, tool sequence, capacity, and SLO threshold. The
pressure monitor records the first eligible natural action when present.
Workflow execution continues independently of that observation; exposure rate
is a mechanism diagnostic and does not exclude a complete endpoint cell.

## 4. Outcomes

Primary failure-inclusive outcomes:

1. Mean workflow JCT.
2. P95 workflow JCT.
3. Completed workflows per second.
4. Workflows meeting the frozen 75-second SLO per second.

Mechanism and cost telemetry:

- actual victim identity, reclaimed blocks, and admission wait;
- critical, off-critical, and total computed prompt tokens;
- retained block-ms;
- TTFT, TPOT, active sequences, and batch occupancy;
- GPU utilization, energy, and GPU-equivalent seconds per workflow;
- workflow stage times and action overhead.

Every terminal failure remains in JCT, throughput, and SLO-goodput estimands.
Missing request-level token telemetry affects only the corresponding token
metric and is reported with coverage.

## 5. Analysis

- Pool complete cells and retain Q1-Q5 as matched clusters.
- Report point estimates, paired cluster-bootstrap 95% confidence intervals,
  and favorable-pair counts for each ACCL-online comparison.
- Treat confidence intervals as uncertainty summaries rather than cell-validity
  gates.
- Report critical-path victim protection and additional off-critical
  recomputation alongside the endpoint metrics.
- Interpret P4ae jointly: endpoint improvement plus an online-versus-blind or
  online-versus-static mechanism contrast supports the criticality claim;
  endpoint improvement without a treatment contrast supports the broader
  retention-system claim with a narrower attribution boundary.

## 6. Execution Order

1. Generate and hash the 25-cell manifest.
2. Run focused unit tests for the five-arm profile, static-DAG signal, leases-off
   semantics, matrix validation, and summary compatibility.
3. Run one five-cell Q1 semantic canary and inspect all five contracts.
4. Run the remaining Q2-Q5 cells without policy or workload tuning.
5. Aggregate endpoints, mechanism telemetry, resource costs, and GPU samples.
6. Run a small stock-vLLM parity canary for naming provenance.
7. Move to the frozen DeepResearch-Bench-derived ODR workload for external
   validity.

## 7. Public Workload Replacement

SWE-Bench is removed from this route because its patch-generation and container
execution structure does not naturally expose parallel candidate branches,
winner selection, fan-in, or long continuation KV reuse.

DeepResearch Bench is the selected public replacement. Freeze the official
repository commit, `query.jsonl` SHA256, task IDs, language, and topics before
execution. Use eight English tasks for an integration canary, then 24 English
tasks across at least six fields for the frozen replication. Search results,
page hashes, decomposition, tool delays, and top-1 decisions are captured once
and replayed identically across arms. P4ae parameters remain unchanged after
the public workload is introduced.

The paper should describe this block as a
`DeepResearch-Bench-derived frozen ODR workload` unless the official RACE/FACT
quality evaluation is also run.

Primary sources:

- DeepResearch Bench paper: <https://arxiv.org/abs/2506.11763>
- Official repository: <https://github.com/Ayanami0730/deep_research_bench>
