# ML-TTL Experimental Pipeline Root-Cause Audit

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Origin Date: 2026-07-31
- Verification Status: ANALYZED
- Version Label: ml_ttl_pipeline_root_cause_audit_v1
- Source: E0a and E1d-E1t frozen result bundles
- Overall Confidence: RED_FLAG for the current contextual-TTL superiority claim;
  CAUTION for the proposed phase-aware lease mainline

## Corrected scientific decision

- `STOP_CURRENT_CONTEXTUAL_TTL_AS_PRIMARY_CLAIM`
- `ADVANCE_PHASE_AWARE_LEASE_TO_ORACLE_GATE`

The current frozen contextual policy has not shown stable end-to-end superiority
over the strongest per-tool value baseline. Continued threshold tuning on the
consumed E1g-E1t populations would add researcher degrees of freedom without
repairing the target mismatch.

The strongest reproducible systems signal is the transition from wall-clock TTL
expiry to arrival-to-admission lease handoff. This mechanism should become the
center of the next research gate. Contextual ML remains an optional pre-arrival
component and must earn its place against a strong fixed baseline on fresh data.

## Why the early results looked optimistic

| Stage | Reported positive result | Actual estimand or intervention | Transfer limitation |
|---|---:|---|---|
| E0a | +35.70 ms/event vs per-tool ECDF | Synthetic utility with a perfectly informative binary feature, fixed `B=200 ms` | Existence proof; no GPU, queue, workflow, or strong value baseline |
| E1d | 5-399 ms cache-hit TTFT benefit | Cold versus complete prefix hit | Cache value calibration; no policy comparison |
| E1f | 39-52 ms expected TTFT benefit | Mechanism-selected value conflicts with designed arrival probabilities | Controlled oracle-like allocation; no learned feature generalization |
| E1g | +4.06 ms/event vs hierarchical ECDF | Offline local-workflow utility | Deterministic topology signal and no GPU scheduling |
| E1h | +7.71 ms/event vs probability-only | Offline value integration | Against `per-tool ECDF + object value`, gain fell to +0.616 ms/event and its 95% CI crossed zero |
| E1i-0 | 12.74 ms lower median workflow wall time | Six mechanism-selected templates with a 60 s canary lease | Selection bias, one repeat, and lease far longer than policy output |
| E1i-1 | -4.39 ms conditional gain | Real 10/20/40 ms TTL, nine workflows, two repeats | First physical strong-baseline screen was negative |
| E1j-1 | +55.60 ms mean JCT, +6.21% relative | Arrival-to-admission claim versus wall-clock expiry with identical per-tool actions | Positive runtime-semantic result; no ML increment |
| E1n | +0.592 ms/event | Gated conditional versus raw conditional | Error-repair comparison; did not establish gated superiority over per-tool |
| E1p | -0.5266% mean relative gain | Gated conditional versus per-tool on 20 fresh physical workflows | Formal strong-baseline result was negative |
| E1s | +5% to +9% throughput at concurrency 2-4 | Six diagnostic workflows in closed waves | Barrier amplification and mechanism-selected population |
| E1t v2 | +0.932% high-load, -0.420% moderate-load | 15 conflict-enriched workflows under open-loop overload | Primary +1% gate failed; both load levels were saturated |

The apparent fall from large pilot gains to weak formal gains follows a regular
pattern. Early stages measured cache value, oracle headroom, weak-baseline
improvement, or a runtime repair. Later stages asked whether the learned policy
beats the strongest baseline in complete workflows. Those quantities have
different denominators and cannot be treated as replications of one effect.

## Root causes

### 1. Baseline drift

The baseline became stronger as the pipeline advanced. E1g emphasized a
hierarchical ECDF comparison. E1h showed that known object value already raises
the per-tool baseline, leaving only +0.616 ms/event for conditional prediction
with a confidence interval spanning harm and benefit. E1n then optimized a gate
against raw conditional errors. E1p finally restored per-tool value as the
primary comparator and returned a negative result.

The pipeline should have placed the pure ML-TTL claim on HOLD at E1h. Later gate
success established error repair within the conditional family and did not
restore headroom over per-tool value.

### 2. Objective mismatch

E0a-E1h optimize an event utility of reuse reward minus TTL occupancy. Physical
experiments optimize workflow JCT or completed workflows per second. Queueing,
parallel critical paths, native LRU reuse, forced eviction, and work conservation
break a one-to-one mapping between event utility and end-to-end performance.

The early probability model predicted whether and when a continuation would
arrive in local workflows. It did not predict whether preserving that object
would reduce the session critical path after GPU admission and cache competition.

### 3. Selection and intervention inflation

E1f and E1i-0 deliberately selected action-divergent, mechanism-covering cases.
E1i-0 also mapped actions to a 60 s lease. This made policy differences physically
visible and was appropriate for mechanism validation. It inflated the apparent
performance opportunity relative to natural workloads and real 10/20/40 ms
actions. E1i-1 removed these conditions and conditional performance became
negative.

### 4. A real runtime semantic defect accounted for the largest physical gain

Before E1j, an on-time continuation could arrive while the cache lease continued
to expire during GPU queueing. E1j converted an unexpired TTL lease into an
arrival claim until first admission. With identical per-tool actions, this
reduced computed continuation tokens by 29.90% and mean JCT by 55.60 ms; the
workflow-cluster 90% interval for relative gain was [2.73%, 9.96%].

This is valid positive evidence for lease semantics. It cannot be credited to ML
feature prediction.

### 5. The offline TTL label shifts under online GPU contention

E1t preserves the local tool process, but the time from an Agent's initial model
turn to its continuation also includes workflow synchronization and GPU progress
of sibling Agents. The frozen TTLs remain 0/10/20/40 ms.

For join workflows, the median load-to-continuation-submit interval was
1000.46 ms at the 300 ms arrival setting and 2160.22 ms at the 150 ms setting.
The corresponding p95 values were 2616.94 and 3884.00 ms. Screen and race
continuations usually arrived within 3-8 ms. A model trained on local tool gaps
therefore encounters a large, topology-specific covariate shift under queueing.

The task features can still predict local search duration, yet local search
duration no longer dominates the reuse interval for join workflows.

### 6. E1t used two overload levels

Offered rates were 3.33 and 6.67 workflows/s. Realized service throughput stayed
near 2.05-2.10 workflows/s. Maximum workflow overlap was 10-13 and 14-15. The
experiment compared two saturation severities and did not measure a
sub-saturation, knee, and overload response curve.

This configuration was a design error. Load points were selected from E1s
closed-wave behavior without first calibrating open-loop service capacity.

### 7. The fixed arrival-claim cap failed under overload

E1t used `arrival_claim_max_ms=1000`. Across v2, 278 continuation objects created
a positive arrival claim. Only 80 reached full release at admission, 32 had a
partial release, and 166 had zero release. At the block level, 4,380 of 14,172
claimed blocks were released at admission; 69.1% were already unavailable.

High-load p95 queue wait was approximately 1.85-2.05 s. The post-arrival lease
therefore expired before admission for much of the protected population. The
runner reported thousands of forced-eviction blocks in each protected arm, so
the intended TTL action was frequently overridden by pressure fallback.

### 8. Closed-wave throughput amplified E1s

E1s starts bounded waves at concurrency 1/2/4. A saved recomputation can advance
the completion of an entire wave, especially when it removes the straggler.
E1t uses open-loop arrivals, allowing other ready work to fill GPU service gaps.
The same local token saving then produces a smaller capacity change. E1s and E1t
measure different queueing systems.

### 9. E1t gains were workflow-concentrated

At high load, `scenario_e::e1h-workflow-0067` contributed a mean raw-versus-
per-tool workflow JCT gain of 494.44 ms across eight repeats. The aggregate mean
gain across all 15 workflows was 58.09 ms. At the 300 ms setting,
`scenario_j::e1h-workflow-0007` contributed a -429.44 ms mean gain. This
concentration is consistent with discontinuous full-prefix hit flips and weakens
the interpretation of a smooth general policy advantage.

### 10. Measurement defects were repaired, but policy headroom stayed small

E1p exposed delayed tool handoff and same-action cache-hit variance. E1q repaired
per-Agent handoff; E1r confirmed mean measurement equivalence after 270 trials.
These corrections improved measurement validity. They did not change the strong
baseline headroom observed at E1h or create a prospective ML advantage in E1t.

## Revised mainline

### Proposed title-level direction

**Phase-Aware, Pressure-Adaptive Leasing for Multi-Agent Continuation Caches**

### Research question

In an open-loop multi-Agent service, can a phase-aware continuation-cache policy
that changes from uncertain pre-arrival retention to budgeted post-arrival
admission protection reduce workflow completion time and recomputation across
calibrated load regimes, relative to wall-clock per-tool TTL and a fixed-duration
arrival claim, without degrading p95 latency or throughput?

### Mechanism

1. `PRE_ARRIVAL`: use a per-tool or contextual survival estimate for the time to
   the next continuation request, including workflow topology and current load.
2. `ARRIVED`: reuse is now known; atomically convert the remaining TTL lease into
   an admission claim.
3. `QUEUED`: allocate a bounded claim budget by recompute value per KV block,
   expected admission wait, queue position, and current GPU cache pressure.
4. `ADMITTED_OR_CANCELLED`: release the claim immediately and audit every state
   transition.

This framing separates two prediction problems. Pre-arrival policy estimates
whether a continuation will arrive soon. Post-arrival policy manages a known
future reuse under capacity competition. A single TTL cannot represent both
phases well.

### Role of ML

ML is a secondary, gated component in the revised line. It may estimate
pre-arrival survival or admission wait/value, provided a prospective oracle test
shows meaningful headroom over per-tool and heuristic policies. The systems
contribution remains valid if the final pre-arrival model is hierarchical ECDF or
a calibrated tree.

## Next gate: E1u

### E1u-0 open-loop load calibration

Use fresh development workflows and baseline-only sessions at offered rates near
1.0, 1.6, 2.1, 2.5, and 3.3 workflows/s. Freeze three regimes from queue wait,
realized overlap, throughput saturation, and KV occupancy: sub-saturation, knee,
and overload. TTL actions cannot be tuned during this stage.

### E1u-1 oracle headroom

At the three frozen loads, compare:

- wall-clock per-tool TTL without arrival handoff;
- per-tool TTL plus fixed 1000 ms arrival claim;
- an offline clairvoyant budgeted claim that knows next admission and actual
  recompute value;
- unprotected native LRU.

The oracle is a go/no-go tool. Require at least 2% workload-weighted JCT or
throughput headroom over the strongest fixed policy, computed-token
non-inferiority, p95 JCT degradation no greater than 1%, and no load regime worse
by more than 1%. If the oracle fails, stop adaptive-lease development on this
hardware and workload.

### E1u-2 prospective policy

Only after the oracle gate passes, develop a pressure-aware heuristic on a
separate development split and freeze it. Add contextual ML only if it improves
the development oracle-regret gap beyond the heuristic. Evaluate once on new
workflows with randomized balanced order and open-loop arrivals.

The primary comparator remains the strongest fixed policy in every stage. Report
weaker baselines as mechanism controls.

## Statistical warnings

| Type | Detail | Affected claim |
|---|---|---|
| Estimand substitution | Event utility, TTFT benefit, lease repair, and workflow throughput were treated as one continuous effect | Current ML-TTL narrative |
| Baseline substitution | Several positive gates used hierarchical, probability-only, or raw conditional baselines | Claimed superiority over per-tool value |
| Selected population | Mechanism-conflict and gate-conflict samples overrepresent actionable cases | Natural workload effect size |
| Load misspecification | E1t measured two overload severities | Load-response claim |
| Dependence and concentration | Repeated workflows and full-prefix hit flips dominate variance | E1s/E1t precision |
| Post-hoc interpretation | E1t paired t intervals and root-cause strata were computed after the frozen decision | Confirmatory status |

## Fallacy scan

- Coverage: 11/11 checked

| Fallacy | Severity | Audit finding | Required control |
|---|---|---|---|
| Simpson's paradox | CAUTION | Aggregate signs differ across load, topology, and workflow | Freeze load and topology strata |
| Ecological fallacy | RED_FLAG | Event utility was repeatedly used to motivate workflow JCT claims | Keep event and workflow estimands separate |
| Berkson's paradox | CAUTION | E1i/E1s/E1t enrich policy-conflict or mechanism cases | Use prevalence-weighted fresh workflows |
| Collider bias | NOTE | Terminal and missed continuations were generally retained | Continue intention-to-treat accounting |
| Base-rate neglect | CAUTION | Conflict-enriched sets hide natural action-divergence prevalence | Report prevalence and workload-weighted gains |
| Regression to the mean | CAUTION | Diagnostic workflows with large hit flips were repeatedly exercised | Freeze fresh workflows before policy selection |
| Survivorship bias | NOTE | Completed trial accounting is complete in E1p/E1t | Preserve failure and cancellation rows |
| Look-elsewhere effect | RED_FLAG | Many sequential mechanisms and thresholds created multiple opportunities for a positive gate | Make E1u oracle the single go/no-go gate |
| Garden of forking paths | RED_FLAG | Baselines and target metrics changed across stages | Freeze one estimand and strongest comparator |
| Correlation and causation | CAUTION | Offline utility gains do not establish physical JCT improvement | Require physical paired intervention |
| Reverse causality | NOTE | Policy actions precede outcomes | Preserve pre-decision feature audit |

## Reproducibility

- Method: deterministic recomputation from frozen JSON plus environment-sensitive
  physical results; no GPU rerun in this audit.
- Verdict: `PARTIALLY_REPRODUCIBLE`.
- Frozen result SHA-256 values were rechecked for E1h, E1j, E1n, E1p, E1s, and
  E1t. E1t raw sessions were re-aggregated for topology gaps, claim lifecycle,
  and workflow concentration.

Primary artifacts:

- `results/e1h/e1h_20260730_frozen_local_search_holdout_v1/summary/result.json`
- `results/e1j/e1j_20260730_qwen3_8b_single_4090_workflow_ab_v2/summary/result.json`
- `results/e1n/e1n_20260730_frozen_gate_confirmatory_evaluation_v1/summary/result.json`
- `results/e1p/e1p_20260730_qwen3_8b_single_4090_confirmatory_physical_ab_v1/summary/result.json`
- `results/e1s/e1s_20260730_qwen3_8b_single_4090_real_workflow_concurrency_v2/summary/result.json`
- `results/e1t/e1t_20260731_qwen3_8b_single_4090_open_loop_load_balanced_v2/summary/result.json`
