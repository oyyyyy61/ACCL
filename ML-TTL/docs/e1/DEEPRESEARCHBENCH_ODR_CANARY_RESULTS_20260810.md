# DeepResearch-Bench ODR GPU Canary Results (2026-08-10)

## 1. Purpose and scope

This D1 canary connects eight frozen DeepResearch-Bench-derived tasks to the real
Qwen3-8B/vLLM GPU workflow. It checks whether the public workload, frozen local
evidence, four-way branching topology, online criticality signal, lease telemetry,
and failure-inclusive endpoint accounting operate end to end under c512 KV pressure.

The run is a single-repeat integration and bottleneck diagnosis. It is not used for
paper effect-size or confidence-interval claims. The frozen 24-task formal split
remains untouched.

## 2. Frozen execution contract

- Profile: `deepresearchbench-odr-canary-three-arm-v1-c512`
- Matrix: `deepresearchbench_odr_canary_c512_d1_v1`
- Arms: ACCL online-aware, capacity-matched criticality-blind, adaptive Continuum
- Tasks: 8 English tasks, 4 frozen candidate branches per task, top-k=1
- Arrivals: 0, 35, 45, 55, 65, 75, 85, and 95 seconds
- GPU KV capacity: 512 physical blocks, 511 usable blocks
- Administrative deadline: 180 seconds; SLO: 75 seconds
- Fresh vLLM server for each arm
- Evidence snapshot and arrival trace shared by all arms

## 3. Endpoint results

| Metric | ACCL aware | Capacity-matched blind | Adaptive Continuum |
|---|---:|---:|---:|
| Valid completed workflows | 4 / 8 | 7 / 8 | 3 / 8 |
| Timed out | 4 | 0 | 4 |
| Failed | 0 | 1 | 1 |
| Failure-inclusive mean JCT | 157.60 s | 130.83 s | 161.03 s |
| Failure-inclusive P95 JCT | 180.00 s | 179.19 s | 180.00 s |
| Throughput | 0.01574 wf/s | 0.02545 wf/s | 0.01091 wf/s |
| SLO-good workflows | 0 | 2 | 1 |
| SLO goodput | 0 | 0.00727 wf/s | 0.00364 wf/s |
| Admission-wait P95 | 22.98 s | 18.33 s | 23.41 s |
| Mean TTFT | 5.72 s | 4.37 s | 6.77 s |
| Weighted TPOT | 37.31 ms | 33.71 ms | 34.87 ms |

These endpoint differences are diagnostic only. Every cell received
`HOLD_P4Z_BASELINE_CELL` because the common workflow protocol checks found model
tool-choice and output-limit drift. A single D1 repeat also has no between-repeat
uncertainty estimate.

## 4. Mechanism and resource results

| Metric | ACCL aware | Capacity-matched blind | Adaptive Continuum |
|---|---:|---:|---:|
| Pressure actions | 26 | 22 | 23 |
| Actual victim generations | 54 | 37 | 23 |
| Reclaimed blocks | 3,270 | 2,601 | 1,835 |
| Eviction-conditioned recompute tokens | 45,999 | 33,299 | 19,726 |
| Critical recompute tokens | 28,315 | 20,865 | 14,142 |
| Off-critical recompute tokens | 17,684 | 12,434 | 5,584 |
| Retained block-ms | 27.92 M | 20.84 M | 6.22 M |
| GPU-equivalent seconds/workflow | 30.95 | 28.21 | 30.08 |
| Energy/workflow | 9.71 kJ | 8.90 kJ | 9.21 kJ |

The capacity-matched blind arm provides the cleanest action-level treatment audit:
19 of 22 actions satisfy the capacity contract; four have a different victim
identity; in three of those four, the aware shadow choice releases lower total
critical-path weight. This supports the intended selection mechanism at the action
level, while the current canary has too few contrasts for an endpoint attribution.

The first over-limit fallback in the aware arm released 12 leases at once because
the active set exceeded the exact-subset limit. This path bypasses v5 victim
selection and is a concrete controller gap. Across the earlier P4ae matrix, four
such fallbacks released 51 leases and 986 blocks for an aggregate immediate deficit
of 24 blocks.

## 5. Bottleneck diagnosis

The observed feedback chain is:

`longer initial decode -> more overlapping workflows and hard leases -> higher retained block-ms -> longer admission -> more victim/recompute -> slower fan-in stages`

Before broad pressure overlap, the first aware workflow already generated 376 more
output tokens than blind and spent 23.2 seconds more in decode, accounting for most
of its 24.6-second JCT difference. Later, four aware and four Continuum workflows
stall between `compress_research` and `final_report_generation`; blind completes
those workflows under a lighter dynamic state.

Two application-level drifts make the D1 loads unequal:

1. The same task-097 branch emits `frozen_search` where turn 2 requires
   `frozen_fetch` in all three arms, so that workflow has no valid top-k decision.
2. Several supervisor calls reach the 512-token output cap. The blind failure exits
   after its first request and removes 18 downstream requests from later pressure;
   Continuum also has a final-report context-limit failure.

The current completion-rate advantage of blind therefore mixes cache-policy effects,
generation-length variance, and early load removal. It cannot yet be presented as a
criticality-treatment endpoint result.

## 6. Paper-mainline interpretation and formal-block decision

The paper continues to test whether online workflow criticality can spend bounded
low-value recomputation, preserve high-value continuation KV, and improve
failure-inclusive JCT, P95, throughput, and SLO goodput under real GPU KV pressure.

D1 advances that mainline at the mechanism level. The public workload reaches real
KV pressure, produces auditable victim identities, and exposes matched actions where
the aware shadow usually releases lower critical-path weight. It also identifies a
controller path that can release far beyond the immediate deficit while bypassing
the frozen v5 ordering. The present endpoint ordering remains contaminated by
unequal request topology, generation-length drift, and model-limit failures.

The disjoint 24-task formal block is paused until the repaired three-cell development
block completes with common workflow topology and without arm-specific output-limit
or context-limit failures. Ordinary workflow timeouts remain in the
failure-inclusive endpoints. This pause adds no dataset, baseline family, selector
score change, or pressure sweep.

## 7. Next bounded experiment

The next development block keeps the selector score, tasks, evidence, arrival trace,
capacity, headroom, TTLs, and deadlines frozen. It contains three fresh-server cells:

1. Repaired-protocol current ACCL.
2. Repaired-protocol ACCL with bounded v5-ranked over-limit fallback.
3. Repaired-protocol capacity-matched criticality-blind.

The DRB-only protocol repair enforces the common researcher tool sequence, freezes
effective supervisor fanout topics to the four candidate phrases, and raises the
supervisor output cap to 768 tokens. Raw model output and parser telemetry remain
recorded.

The controller variant only changes the over-limit fallback. It orders individual
leases with the existing v5 expected-loss key, preserves the arrival guard, and
releases the shortest ranked prefix that produces the first admission flip. Exact
subset selection, v5 ranking, adaptive headroom, TTLs, and normal release paths stay
unchanged.

The block is successful as a development diagnosis when all arms execute the same
workflow topology and the variant shows its intended fallback exposure. Lower
release overshoot, retained block-ms, admission wait, and critical recompute are
mechanism evidence; completion, failure-inclusive JCT, throughput, SLO goodput, and
GPU seconds determine whether that mechanism improves system utility. Compute token
direction has no hard gate.

If the controller variant improves the endpoint and resource profile, it advances to
the disjoint 24-task DeepResearch-Bench formal matrix with adaptive Continuum, fixed
retention, and leases-off/vLLM-equivalent references restored. If endpoints remain
flat while the controller metrics improve, the next diagnosis is limited to
scheduler/service-rate interaction at `compress_research` and final fan-in.

## 8. Artifacts

- Result summary: `results/e1u/deepresearchbench_odr_canary_result_c512_d1_v1_20260810.json`
- Raw results: `results/e1u_deepresearchbench_odr_canary_c512_d1_v1_20260810/`
- Matrix manifest: `results/e1u/deepresearchbench_odr_canary_manifest_c512_d1_v1_20260810.json`
- Arrival trace: `data/e1u/deepresearchbench_odr_canary_arrival_trace_v1.json`
- Frozen evidence: `data/e1u/deepresearchbench_odr_canary_evidence_v1.json`

## 9. F1 bounded controller diagnosis

F1 compared the frozen current ACCL controller, the same v5 ranking with a
ranked-prefix over-limit release, and the capacity-matched criticality-blind arm.
The ranked-prefix branch reduced one local over-limit release, yet produced more
pressure actions, victims, retention, and recomputation over the full run. Endpoint
directions were mixed, and the ranked/blind final-report paths still encountered the
old 4096-token context limit. F1 therefore closes the controller branch: the current
ACCL release rule advances, while v5 ranking and selector scores remain frozen.

The final-report context budget was then repaired uniformly for all
DeepResearch-Bench arms. The report cap is 1,280 generated tokens; the largest
observed prompt plus this cap stays below the 4,096-token model context. This is a
workflow protocol repair shared by every arm and does not change cache policy.

F1 artifact:
`results/e1u/deepresearchbench_odr_controller_result_c512_f1_v1_20260810.json`
(SHA-256
`77b7c1438a58d6144a0fdf03e2da38f57aca47927c473687c15532d3e7b5ea6e`).

## 10. D2 repaired mainline validation

D2 ran three fresh-server cells with the repaired common protocol: current ACCL,
capacity-matched criticality-blind ACCL, and the paper-derived adaptive-TTL
Continuum reproduction. All arms executed 152 requests with the same four-way
workflow topology. There were no context overflows, tool-protocol failures, or
parser failures. The Continuum reproduction had one genuine 180-second workflow
timeout.

One ACCL workflow and one blind workflow had an intermediate `compress_research`
request finish at its 768-token output cap. Both continued through supervisor and
successful final-report generation. Workflow completion now depends on the terminal
report, request failures, and the frozen deadline; intermediate length finishes are
kept as diagnostics. A summary-only compatibility repair reclassifies these two D2
records without modifying raw JSONL artifacts.

| Failure-inclusive endpoint | Current ACCL | Criticality-blind | Adaptive-TTL Continuum reproduction |
|---|---:|---:|---:|
| Completed workflows | 8 / 8 | 8 / 8 | 7 / 8 |
| Mean JCT | 104.068 s | 113.035 s | 156.234 s |
| P95 JCT | 119.974 s | 133.273 s | 178.990 s |
| Throughput | 0.039992 wf/s | 0.039587 wf/s | 0.026881 wf/s |
| SLO-good workflows | 2 | 0 | 1 |
| SLO goodput | 0.009998 wf/s | 0 | 0.003840 wf/s |

Current ACCL lowers mean/P95 JCT by 7.93%/9.98% relative to the
capacity-matched blind treatment. Throughput is 1.02% higher, and two ACCL
workflows meet the frozen SLO while the blind arm has none. Relative to the
paper-derived adaptive-TTL Continuum reproduction, current ACCL lowers mean/P95 JCT
by 33.39%/32.97%, raises throughput by 48.77%, and raises SLO goodput by 160.35%.

## 11. D2 mechanism and cost chain

| Mechanism or cost metric | Current ACCL | Criticality-blind | Adaptive-TTL Continuum reproduction |
|---|---:|---:|---:|
| Actual victim generations | 61 | 53 | 19 |
| Reclaimed blocks | 3,894 | 3,725 | 1,489 |
| Retained block-ms | 12.939 M | 17.819 M | 1.834 M |
| Eviction-conditioned recompute tokens | 40,249 | 42,590 | 14,366 |
| Critical-path recompute tokens | 27,471 | 30,750 | 8,782 |
| Off-critical recompute tokens | 12,778 | 11,840 | 5,584 |
| All computed tokens | 115,508 | 110,882 | 109,578 observed* |
| GPU-equivalent seconds/workflow | 23.225 | 23.246 | 31.721 |
| Energy/workflow | 7.305 kJ | 7.406 kJ | 10.103 kJ |

Relative to the blind treatment, ACCL spends 7.92% more eviction-conditioned
off-critical recomputation while reducing critical-path recomputation by 10.66%
and total eviction-conditioned recomputation by 5.50%. All computed tokens rise by
4.17%, while GPU-equivalent time per workflow remains essentially equal and energy
per workflow is 1.36% lower. This is the intended systems trade: bounded inexpensive
work moves away from critical continuations and the endpoint improves.

The blind treatment exposes 27 capacity-matched actions. Victim identity differs in
two actions; reclaimed capacity differs by only one block in each case, while the
ACCL choices carry 54.9% less aggregate critical-path weight. The other 25 actions
select the same victim, showing that attribution is concentrated in a small natural
treatment subset rather than manufactured by unequal release capacity.

The Continuum timeout omits one request's token and timing telemetry. Its computed
token totals are therefore descriptive observed totals; failure-inclusive endpoint
accounting still includes the timeout.

## 12. Evidence status and formal progression

D2 is a positive, single-repeat mainline validation. It provides a complete causal
chain at development scale:

`online criticality -> lower-value matched victims -> recomputation shifted away
from the critical path -> lower mean/P95 JCT and positive SLO completions at bounded
GPU cost`

The single repeat does not estimate run-to-run uncertainty. Bootstrap intervals
that collapse to the D2 point estimate are not used as confidence intervals. The
next experiment is the frozen disjoint 24-task prospective block with four arms:
current ACCL, capacity-matched criticality-blind ACCL, fixed retention, and the
paper-derived adaptive-TTL Continuum reproduction. It keeps c512 pressure, the
repaired workflow protocol, task evidence, model, SLO, deadline, and arm-invariant
arrival trace fixed. No selector or controller tuning occurs after seeing D2.

D2 artifacts:

- Corrected result summary:
  `results/e1u/deepresearchbench_odr_mainline_validation_result_c512_d2_v1_corrected_20260810.json`
- Legacy raw-terminal-semantics summary retained for audit:
  `results/e1u/deepresearchbench_odr_mainline_validation_result_c512_d2_v1_raw_semantics_20260810.json`
- Raw cell artifacts:
  `results/e1u_deepresearchbench_odr_mainline_validation_c512_d2_v1_20260810/`
- Matrix manifest:
  `results/e1u/deepresearchbench_odr_mainline_validation_manifest_c512_d2_v1_20260810.json`

## 13. Frozen H1 prospective protocol

H1 extends D2 to the disjoint 24-task formal split without further policy tuning.
The task set covers 17 topics and six prompts from each frozen prompt-length band.
Each task has four deterministic, equal-length evidence cards and one balanced
post-fetch winner. The real DeepResearch-Bench query prompts come from the pinned
Apache-2.0 artifact; the 96 evidence cards are authored local systems fixtures.
Accordingly, H1 supports systems-serving claims and does not claim RACE, FACT,
answer quality, or an official DeepResearch-Bench score.

| Frozen item | H1 value |
|---|---|
| Matrix | `deepresearchbench_odr_formal_c512_h1_v2` |
| Workflows per arm | 24 |
| Pressure trace | Three open-loop waves, eight workflows per wave |
| Wave starts | 0, 240, and 480 seconds |
| Arms | Current ACCL; capacity-matched blind; fixed retention; adaptive-TTL Continuum reproduction |
| KV capacity | 512 physical blocks, 511 usable blocks |
| Brief/supervisor/final caps | 1,024 / 768 / 1,280 tokens; brief limited to 400 words |
| SLO / administrative deadline | 75 / 180 seconds |
| Policy state | v5 selector and current release controller frozen |
| Compute direction | Descriptive; no lower-compute success gate |

The v2 protocol supersedes an excluded v1 diagnostic attempt. During that attempt,
the telemetry consumer stopped draining lease events after recording the first
natural pressure target; the 24-workflow cell then exceeded the bounded 65,536-event
buffer. A separate long task reached the 768-token structured-brief cap. V2 keeps
the workload, four arms, arrival trace, pressure, selector, and controller fixed. It
continues an arm-invariant low-frequency snapshot drain through workflow completion
and gives the structured brief a 400-word prompt contract with a 1,024-token parsing
cap. No v1 endpoint enters a formal aggregate.

The four arms run in the frozen H1 order with a fresh server for every cell. H1 has
one repeat block and is marked `powered_comparison=false`. Its primary outputs are
prospective point estimates and mechanism/resource measurements. The summary labels
the repeat-block confidence interval as `unavailable_single_repeat`; numeric
bootstrap quantiles that collapse to the point estimate are not interpreted as
run-to-run uncertainty.

All three waves share one session. Throughput and SLO goodput therefore describe the
entire open-loop trace from its first arrival through final drain, including the
predefined spacing between waves. Mean and P95 JCT remain workflow-level metrics
over all 24 submissions. A later repeat with a different arm order is considered
only after H1 shows whether the endpoint and critical/off-critical recomputation
directions reproduce.

H1 frozen artifacts:

- Query source:
  `data/e1u/deepresearchbench_query_469cce54.jsonl`
- Evidence snapshot:
  `data/e1u/deepresearchbench_odr_formal_evidence_v1.json`
- Arrival trace:
  `data/e1u/deepresearchbench_odr_formal_arrival_trace_v1.json`
- Matrix manifest:
  `results/e1u/deepresearchbench_odr_formal_manifest_c512_h1_v2_20260810.json`
- Launcher:
  `tools/deepresearchbench_run_formal_h1_20260810.sh`

## 14. H1 prospective results

All four H1 v2 cells completed with `BASELINE_CELL_VALID`. Each arm submitted the
same 24 workflows on the frozen three-wave trace. Failures and 180-second
administrative timeouts remain in the endpoint denominators. Source, task,
protocol, fresh-server, reset, and GPU-sampling checks passed; no event-buffer
overflow, HTTP 500, OOM, or brief-length protocol error occurred. The excluded H1
v1 diagnostic attempt contributes no endpoint observation.

| Failure-inclusive endpoint | Current ACCL | Criticality-blind | Fixed retention | Adaptive-TTL Continuum reproduction |
|---|---:|---:|---:|---:|
| Completed workflows | 15 / 24 | 22 / 24 | 3 / 24 | 17 / 24 |
| Mean JCT | 152.554 s | 133.790 s | 167.232 s | 152.175 s |
| P95 JCT | 179.999 s | 178.607 s | 179.999 s | 179.999 s |
| Throughput | 0.020217 wf/s | 0.031201 wf/s | 0.003974 wf/s | 0.023930 wf/s |
| SLO-good workflows | 1 | 3 | 1 | 2 |
| SLO goodput | 0.001348 wf/s | 0.004255 wf/s | 0.001325 wf/s | 0.002815 wf/s |
| Admission-wait P95 | 22.156 s | 14.829 s | 64.690 s | 21.061 s |

Relative to fixed retention, ACCL lowers failure-inclusive mean JCT by 8.78%,
raises throughput by 408.79%, and completes 15 workflows rather than three. This
prospective result supplies strong systems evidence that active lease release
prevents the severe admission and service-rate collapse seen under hard retention.
The 75-second SLO has one good workflow in each of these two arms, so their 1.76%
goodput difference is not treated as a substantive SLO effect.

The criticality treatment has a different H1 direction from D2. Relative to the
capacity-matched blind arm, current ACCL has 14.02% higher mean JCT, 35.21% lower
throughput, and seven fewer completions. Relative to the paper-derived adaptive-TTL
Continuum reproduction, mean JCT is within 0.25%, while ACCL completes two fewer
workflows and has 15.52% lower throughput. The 180-second administrative deadline
saturates P95 for ACCL, fixed retention, and Continuum; their nearly equal P95
values therefore carry little treatment-resolution by themselves.

## 15. H1 mechanism interpretation

| Mechanism or service metric | Current ACCL | Criticality-blind | Fixed retention | Adaptive-TTL Continuum reproduction |
|---|---:|---:|---:|---:|
| Actual victim generations | 181 | 150 | 0 | 54 |
| Reclaimed blocks | 12,909 | 10,296 | 0 | 4,823 |
| Admission release actions | 106 | 83 | 0 | N/A* |
| Eviction-conditioned recompute tokens | 140,366 | 104,968 | 0 | 53,123 |
| Critical eviction recompute tokens | 95,452 | 73,628 | 0 | 36,128 |
| Off-critical eviction recompute tokens | 44,914 | 31,340 | 0 | 16,995 |
| Retained block-ms | 51.46 M | 56.48 M | 251.28 M | 17.79 M |
| Mean TTFT | 5.487 s | 4.492 s | 12.047 s | 5.049 s |
| Weighted TPOT | 33.69 ms | 30.82 ms | 30.27 ms | 32.25 ms |
| Active-sequence occupancy | 0.737 | 0.705 | 0.222 | 0.734 |
| GPU-equivalent seconds/workflow | 30.09 | 27.93 | 24.39 | 28.54 |

\* Continuum pressure checks use a different action-evidence unit. Its comparable
release evidence is the 54 victim generations and 4,823 reclaimed blocks.

ACCL retains 8.90% fewer block-ms than blind, while it executes 27.7% more release
actions and 33.7% more eviction-conditioned recomputation. Admission-wait P95 rises
49.4%, mean TTFT rises 22.2%, and GPU-equivalent seconds per workflow rise 7.7%.
The main separation begins in wave 2: ACCL records 41 release actions versus 28,
more KV-blocked episodes, and substantially more critical and off-critical
recomputation. This is consistent with a release/reacquisition feedback loop that
converts lower retention into extra churn before fan-in completes.

Natural criticality exposure is limited in H1. Of 83 blind-arm actions with a
comparable aware shadow, 80 match victim count and reclaimed capacity within two
blocks. Six actions change victim identity, and only three select a lower
critical-path-weight tuple under the aware ordering. Aggregate aware shadow
critical-path weight is 0.31% lower than blind. Thus H1 strongly evaluates active
release against fixed retention, while it gives the aware ranking few opportunities
to produce a distinct victim intervention.

Observed request-token telemetry is missing for 8, 2, 21, and 6 failed or timed-out
requests in ACCL, blind, fixed, and Continuum, respectively. Workflow outcomes,
failure-inclusive JCT, throughput, and goodput remain complete. Computed-token,
compute-amplification, and fine-grained request-timing comparisons remain
descriptive under this coverage.

H1 contains one frozen arm order (`aware -> blind -> fixed -> Continuum`) and one
repeat. The summary therefore reports point estimates and labels repeat-block
confidence intervals `unavailable_single_repeat`. The next bounded experiment is
H2, containing only the two treatment arms in reversed order (`blind -> aware`). It
reuses the same 24 tasks, arrival trace, c512 pressure, model, deadlines, workflow
protocol, selector, release controller, and fresh-server contract.

H2 has one direct decision rule. If aware again enters the higher-action,
higher-recompute, longer-admission state and loses endpoint utility, subsequent
development targets lease release/reacquisition and admission feedback while the
selector score stays frozen. If the treatment direction materially narrows or
reverses, the evidence points to order or run variance and the paper reports the
counterbalanced pair before any mechanism change. Fixed retention and Continuum are
not rerun in H2 because H1 already supplies valid reference cells and they do not
answer this treatment-order question.

H1 result artifacts:

- Formal summary:
  `results/e1u/deepresearchbench_odr_formal_result_c512_h1_v2_20260810.json`
- Raw cell artifacts:
  `results/e1u_deepresearchbench_odr_formal_c512_h1_v2_20260810/`
- Excluded v1 diagnostic marker:
  `results/e1u/deepresearchbench_odr_formal_h1_v1_attempt0_hold_20260810.json`

## 16. H2 reversed-order treatment result

H2 executed the same frozen 24-task trace with the cell order reversed to
`blind -> aware`. Both cells are `BASELINE_CELL_VALID`; each contains 456 requests,
624 tool events, and the complete 24-workflow topology. Their source hashes,
arrival offsets, model and GPU geometry, workflow protocol, selector, and release
controller match. Lease-event counts exceed the old 65,536-event limit in both
cells without buffer overflow. Each server log contains one non-blocking Hermes
JSON parsing warning; both requests returned HTTP 200 and neither workflow topology
lost an event. Request telemetry is missing only for the four timed-out workflows
in each arm.

| Failure-inclusive endpoint | Current ACCL | Criticality-blind | ACCL delta |
|---|---:|---:|---:|
| Completed workflows | 20 / 24 | 19 / 24 | +1 workflow |
| Mean JCT | 151.539 s | 143.885 s | +5.32% |
| P95 JCT | 179.999 s | 179.999 s | Saturated tie |
| Throughput | 0.026490 wf/s | 0.025166 wf/s | +5.26% |
| SLO-good workflows | 2 | 2 | 0 |
| SLO goodput | 0.002649 wf/s | 0.002649 wf/s | 0% |
| Admission-wait P95 | 20.648 s | 22.603 s | -8.65% |

Reversing cell order removes the H1 completion and throughput deficit: ACCL moves
from seven fewer completions and 35.21% lower throughput in H1 to one more
completion and 5.26% higher throughput in H2. SLO goodput converges from a threefold
count difference to an exact tie. The mean-JCT gap narrows from 18.764 seconds to
7.654 seconds, a 59.2% reduction, but remains unfavorable to ACCL. P95 remains
administratively censored near 180 seconds.

The two counterbalanced blocks reveal both order sensitivity and residual latency
cost. ACCL mean JCT is stable across H1 and H2 (152.554 and 151.539 seconds), while
blind changes from 133.790 to 143.885 seconds. A descriptive additive 2x2
decomposition gives a 13.209-second average aware-minus-blind policy gap and a
5.555-second first-position penalty per arm. This decomposition has only two blocks
and is reported as diagnosis rather than inferential statistics. Across individual
tasks, 9/24 treatment signs flip; 12 remain slower under ACCL in both blocks and
three remain faster. In H2, wave 1 favors ACCL completion and mean JCT, while waves
2 and 3 retain 13.36% and 12.80% mean-JCT penalties.

The appropriate H1+H2 conclusion is endpoint convergence with a persistent service
latency cost. The strong H1 statement that blind dominates every endpoint does not
survive order reversal. The formal pair also does not yet establish an overall
criticality-aware benefit because mean JCT remains higher in both blocks and the
75-second SLO goodput is lower or tied.

## 17. H2 mechanism diagnosis and bounded repair

| Mechanism or service metric | Current ACCL | Criticality-blind | ACCL delta |
|---|---:|---:|---:|
| Admission release actions | 99 | 92 | +7.61% |
| Actual victim generations | 164 | 158 | +3.80% |
| Reclaimed blocks | 11,336 | 10,966 | +3.37% |
| Retained block-ms | 52.29 M | 56.46 M | -7.38% |
| Critical eviction recompute tokens | 84,894 | 78,542 | +8.09% |
| Off-critical eviction recompute tokens | 54,402 | 42,565 | +27.81% |
| Total eviction recompute tokens | 139,296 | 121,107 | +15.02% |
| Mean admission wait | 4.072 s | 4.743 s | -14.14% |
| Mean TTFT | 5.153 s | 5.452 s | -5.48% |
| Mean TPOT | 35.61 ms | 32.48 ms | +9.64% |
| GPU-equivalent seconds/workflow | 30.63 | 28.83 | +6.26% |

H2 shows that more aggressive release improves admission, TTFT, occupancy,
completion, and throughput, while recomputation and decode cost keep mean JCT
higher. The same mechanism direction appears in H1: ACCL retains fewer block-ms but
has higher critical recomputation, off-critical recomputation, TPOT, and GPU cost.

The action-level ranking has a beneficial but sparse intervention surface. In H2,
90/92 blind actions satisfy the count and reclaimed-capacity match; seven change
victim identity and six give the aware shadow lower critical-path weight. Across H1
and H2, only 13/175 comparable actions change identity and 9/175 lower critical
weight. This supports keeping the v5 selector score frozen while addressing the
release lifecycle around it.

The concrete lifecycle error is in optional adaptive headroom. The basic subset is
the smallest v5-ranked set that completes the current admission flip. An optional
extra lease is then released to create bounded future headroom. Of these extras,
22/45 in H1 and 22/52 in H2 are classified as critical. These leases are outside
the immediate deficit-closing set, yet they can include winner, fan-in, or backbone
continuations. Their release explains how admission improves while critical
recompute and decode cost remain elevated.

The next development change is therefore limited to optional-extra eligibility:
the deficit-closing subset keeps the frozen v5 ordering and current behavior; an
extra headroom lease may be selected only when it is off-critical and not
confirmed-pending. If no eligible extra exists, release stops at the base subset.
The first validation compares current ACCL with this guarded-headroom ACCL on the
same formal trace and c512 pressure. Primary diagnosis uses critical recomputation,
admission/TTFT, TPOT, failure-inclusive mean JCT, completion, throughput, and GPU
cost. Computed-token direction remains descriptive and no selector-score change is
introduced.

H2 artifacts:

- Formal result summary:
  `results/e1u/deepresearchbench_odr_formal_reverse_ab_result_c512_h2_v1_20260810.json`
  (SHA-256
  `14fc130bb125411d86ebb1be89627383b6e3080f269a15d13a91126eaa3b4b83`)
- Matrix manifest:
  `results/e1u/deepresearchbench_odr_formal_reverse_ab_manifest_c512_h2_v1_20260810.json`
  (SHA-256
  `e0efe8c0d3c3fec035832321c5e43d020288bb046215a155f54ec459a644f969`)
- Raw cell artifacts:
  `results/e1u_deepresearchbench_odr_formal_reverse_ab_c512_h2_v1_20260810/`
