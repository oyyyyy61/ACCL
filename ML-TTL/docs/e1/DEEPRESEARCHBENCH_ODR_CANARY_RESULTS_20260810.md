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

## 14. H1 v2 formal result

The frozen H1 v2 matrix completed all four fresh-server cells. Every cell has
`decision_status=BASELINE_CELL_VALID`, all required failure-inclusive artifacts
are present, and all 24 submitted workflows per arm enter the aggregate.

| Failure-inclusive endpoint | Current ACCL | Criticality-blind | Fixed retention | Adaptive-TTL Continuum |
|---|---:|---:|---:|---:|
| Valid completed workflows | 15 / 24 | 22 / 24 | 3 / 24 | 17 / 24 |
| Timed out | 8 | 2 | 21 | 6 |
| Truncated | 1 | 0 | 0 | 1 |
| Mean JCT | 152.554 s | 133.790 s | 167.232 s | 152.175 s |
| P95 JCT | 179.999 s | 178.607 s | 179.999 s | 179.999 s |
| Throughput | 0.020217 wf/s | 0.031201 wf/s | 0.003974 wf/s | 0.023930 wf/s |
| SLO-good workflows | 1 | 3 | 1 | 2 |
| SLO goodput | 0.001348 wf/s | 0.004255 wf/s | 0.001325 wf/s | 0.002815 wf/s |

Current ACCL is 14.02% slower in mean JCT and 35.21% lower in throughput than
the capacity-matched blind treatment. Against adaptive-TTL Continuum, mean JCT
is 0.25% higher and throughput is 15.52% lower. ACCL improves mean JCT by
8.78% and throughput by 408.79% over fixed retention, whose 21 timeouts leave
only three completed workflows. P95 is saturated near the 180-second deadline
for every arm and does not provide useful separation.

The mechanism audit records 106 ACCL actions and 83 blind actions. ACCL releases
181 victim generations and 12,909 blocks, compared with 150 victims and 10,296
blocks for blind. It has 8.90% lower retained block-ms, while
eviction-conditioned recomputation is 33.72% higher. Observed total computed
tokens are 4.18% higher, with incomplete terminal token telemetry in both arms.
GPU-equivalent seconds per workflow are 30.088 for ACCL and 27.932 for blind;
energy per workflow is 9.52 kJ and 8.81 kJ, respectively.

The blind action audit contains six natural victim-identity contrasts with more
than one matched candidate; the aware shadow has lower aggregate critical-path
weight in three. This confirms limited selector exposure. The endpoint loss is
accompanied by more actions, more release overshoot, more recomputation, and
higher GPU cost, so D2's positive development result does not generalize to the
larger three-wave H1 load under the current controller.

H1 contains one matched repeat block. Its bootstrap quantiles collapse to the
observed point estimate and do not measure run-to-run uncertainty. The formal
result supports a negative boundary for the current policy and motivates a
bounded diagnosis of action frequency and release overshoot before another
formal performance matrix.

H1 v2 compact result:
`results/e1u/deepresearchbench_odr_formal_result_c512_h1_v2_20260810.json`
(SHA-256
`a30cefb3045169107dd65e4aee948064abfe92581877d2a8613ba7b9c3f381e3`).
