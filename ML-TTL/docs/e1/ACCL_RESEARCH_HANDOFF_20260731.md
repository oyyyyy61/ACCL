# ACCL Research Handoff

## Material Passport

- Origin Skill: academic-research-suite / academic-pipeline + experiment-agent
- Origin Stage: research evidence formation
- Origin Date: 2026-07-31
- Version Label: accl_research_handoff_v10
- Evidence Cutoff: 2026-08-06
- Verification Status: ANALYZED
- Current Execution Gate: `P4AA_PROSPECTIVE_MATRIX_COMPLETE`; the paper mainline
  now centers on how frozen online selection and release budgeting convert into
  end-to-end system utility
- Current Claim Gate: `SUPPORT_RATE_ENDPOINTS_HOLD_JCT_GAIN`
- Overall Confidence: high for P4aa artifact integrity, failure-inclusive endpoint
  accounting, resource-budget accounting, and action auditability; moderate for
  the favorable throughput/goodput direction under three matched blocks;
  inconclusive for mean/P95 JCT gain and consistent critical-lease protection
- Supersession Rule: Section 0 is the current checkpoint. Sections 1--8 retain
  the historical evidence and implementation record through 2026-08-01; Section
  0 controls whenever a status, next gate, or threshold conflicts with those
  sections. The revised central question and claim hierarchy follow Section 0.

## 0. 2026-08-06 Current Checkpoint

### 0.1 Mainline decision

The paper mainline is ACCL under real GPU KV pressure: use online workflow
criticality to protect high-value continuation KV, release low-value,
off-critical, or future-unused leases, and accept bounded off-critical
recomputation when that trade improves system service. The paper-facing research
question is:

> Under real GPU KV pressure, can ACCL use online workflow criticality, pay
> bounded off-critical recomputation, and protect high-value continuation KV to
> reduce failure-inclusive mean and P95 workflow JCT and improve throughput and
> workflow-JCT SLO goodput relative to fixed retention and exact Continuum?

The causal evidence chain is fixed as
`online criticality -> ranked release and release budget -> admission/queueing,
critical progress, retained block-ms, and recomputation -> GPU service behavior
-> workflow JCT/tail/throughput/SLO goodput`. Actual victim identity and reclaimed
blocks remain causal diagnostics. A smaller victim count or lower recomputation
does not by itself establish mechanism success. Computed-token direction has no
hard requirement. Additional computation becomes unacceptable only when the
preregistered GPU-hours, energy, or compute-amplification budget is exceeded.

Evaluate an action through the complete system utility:

```text
action utility
= admission/queueing/critical-progress benefit
- critical-path recomputation latency
- action overhead
- added GPU compute cost
```

Mean workflow JCT is primary. P95, throughput, SLO goodput, admission wait,
critical and off-critical computed tokens, retained block-ms, serving telemetry,
and action cost are co-reported outcomes. They are interpreted together rather
than converted into independent directional gates.

The completed nine-cell P4aa prospective matrix is the current paper-facing
system result. With the v5 ranking frozen and bounded adaptive headroom enabled,
ACCL has favorable failure-inclusive mean/P95 JCT point estimates against fixed
retention and exact Continuum, although all four JCT intervals cross zero.
Throughput and 75-second SLO-goodput improve against both baselines, and their
paired 95% intervals exclude zero in the favorable direction. The present claim
therefore supports service-rate and SLO-goodput gains on this frozen workload;
mean/P95 JCT improvement remains unresolved.

The repaired P4z result remains the preceding negative system baseline and the
motivation for testing release budget and selection-to-service conversion. Its
victim and recomputation reductions did not yield a Continuum endpoint gain.
P4aa supersedes it as the current prospective comparison without changing any
P4z estimand or artifact.

The v4/v5 work now serves as component-correctness evidence. It establishes
lifecycle accounting, causal online ranking inputs, selector-to-applied-victim
conservation, and bounded action integrity. Their same-victim canaries leave the
incremental v5 treatment unidentified, and further v4/v5 disagreement search is
outside the active mainline. ACCL, fixed retention, and exact Continuum remain
distinct assigned cache-management treatments for the system question.

The experiment must remain at `--num-gpu-blocks-override 512` (511 blocks are
available at runtime). The previously discussed 640-block configuration is
withdrawn from both conformance and performance evaluation. Increasing capacity
would change the target resource conflict and could hide the admission cost of
protecting critical supervisor KV.

A fresh server remains mandatory for every scientific arm. Freshness only
clears cumulative admission counters, cache, leases, and retention state; it
does not change the frozen capacity or workload. A conformance gate and a
canary must use separate server instances.

#### 0.1.1 Repaired P4z workflow-baseline matrix

The earlier v1 aggregate is superseded. Both baseline arms had all 24 workflows
wait on a policy-dependent `pressure_probe_observed` barrier, so their zero
completion and apparent ACCL gains did not identify a cache-policy effect. The
v4 runner removes that barrier for natural matrix arms and requires all completed
workflows to execute the same three branches, planner ranks, tool sequence, and
final-report path. The frozen MCP server is also preflighted before execution.

The repaired B1--B6 matrix contains six matched order blocks, 18 fresh-server
cells, two workflows per cell, 10,000 matched-block bootstrap draws, and seed
`20260806`. All arms produced 32 request rows and 40 tool events per cell with
clean coordinator and branch topology. The original B2 fixed cell had one hard
lease acquisition failure and is excluded. A telemetry-only adapter patch added
the bounded first-failure message, and a clean B2 fixed replacement passed every
cell check. The final aggregate combines that replacement with the other 17 v4
cells under an explicit two-manifest source ledger.

Five ACCL cells retain the raw diagnostic
`hard_continuation_state_not_missing=false`. Each maps to one lease acquisition,
one earlier ACCL action terminal release, and one later idempotent
`terminal_confirmed/missing` update, with no later event for the lease. Existing
scientific-status and final-state checks remain clean. The bounded lineage audit
therefore includes these cells without weakening treatment or workflow checks.

The pooled failure-inclusive results are:

| Metric | ACCL-v5 | fixed | exact Continuum |
|---|---:|---:|---:|
| Valid completed / submitted workflows | 12 / 12 | 11 / 12 | 12 / 12 |
| Actual retained-owner victim generations | 5 | 0 | 39 |
| Action-attributed reclaimed blocks | 290 | 0 | 2900 |
| Admission wait P95 (ms) | 1923.410 | 1470.416 | 1847.045 |
| Continuation computed prompt tokens | 64894 | 64591 | 69838 |
| All-request computed prompt tokens | 114334 | 113418 | 119289 |
| Compute amplification | 0.386203 | 0.384049 | 0.397194 |
| Failure-inclusive mean workflow JCT (ms) | 63725.734 | 64488.108 | 59926.880 |
| Failure-inclusive workflow JCT P95 (ms) | 68838.577 | 82134.376 | 66192.252 |
| Throughput (workflows/s) | 0.030183 | 0.025933 | 0.031701 |
| 75-second SLO-good workflows | 12 / 12 | 10 / 12 | 12 / 12 |
| 75-second SLO goodput (workflows/s) | 0.030183 | 0.023575 | 0.031701 |

Against fixed retention, ACCL's point estimates improve mean JCT by 1.182%, P95
by 16.188%, throughput by 16.388%, and SLO goodput by 28.027%. Their paired 95%
CIs are respectively `[-7.014%, +4.852%]`, `[-26.575%, +4.497%]`,
`[-4.712%, +61.423%]`, and `[-4.712%, +82.809%]`; all cross zero. Admission-wait
P95 is 30.807% higher with CI `[-0.716%, +290.155%]`. Continuation computed
tokens differ by +0.469% with CI `[-3.056%, +4.861%]`. The repaired matrix
therefore shows favorable fixed-baseline point estimates for tail and goodput,
with insufficient six-block evidence for a definitive system gain.

Against exact Continuum, ACCL mean JCT is 6.339% higher with paired 95% CI
`[+0.958%, +11.711%]`. P95 is 3.998% higher with CI
`[-2.549%, +10.044%]`; throughput and SLO goodput are 4.791% lower with CI
`[-10.700%, +1.193%]`. Admission-wait P95 is 4.134% higher with CI
`[-42.240%, +159.387%]`. No admission, tail, throughput, or goodput advantage is
supported over Continuum.

The realized action contrast is large. ACCL uses 5 victims and 290 reclaimed
blocks, compared with Continuum's 39 and 2900, reductions of 87.179% and 90.000%.
Continuation computed tokens fall 7.079% with CI `[-9.975%, -3.638%]`; all
computed tokens fall 4.154% with CI `[-6.854%, -1.208%]`; compute amplification
falls 2.767% with CI `[-4.513%, -0.987%]`. All five ACCL actions are predicted
admission flips and all five target requests are admitted after revocation.
Continuum records 39 pressure actions and no unresolved pressure events. These
measurements support action accounting and cost characterization; the endpoint
results determine whether the action mechanism delivers useful system service.

A descriptive stage audit locates the end-to-end gap outside the pooled
admission-wait result. ACCL versus Continuum mean `compress_research` wall time is
12.988 versus 10.442 seconds, and final-report wall time is 19.451 versus 17.463
seconds. These serial-tail stages account for most of the observed JCT direction;
their generated output lengths also vary across arms. This audit supports one
bounded prospective tuning/validation step and does not authorize post-hoc
changes to the completed v4 estimand.

The final result artifact is
`results/e1u/p4z_three_arm_c768_paired_results_v4_repaired_20260806.json`, SHA256
`8163406028ff83b4bb02d9308bc4528c95733841aabd1ff5dde583ddbdbb5c3a`.

#### 0.1.2 Selection oracle and post-admission timing diagnosis

The planned offline hindsight oracle is complete. Five of the six ACCL blocks
contain an eligible pressure episode; B5 is explicitly excluded as
`NO_ELIGIBLE_PRESSURE_EPISODE`. Across 166 feasible subsets and 25 candidate
leases, the runtime selector and hindsight oracle choose the same
`pruned_no_child` victim in every eligible block. Runtime loss, oracle loss,
selection regret, and reported headroom are all zero. Both runtime and oracle
search only subsets that can satisfy the estimated current admission deficit.
This result establishes victim identity within that constrained feasible set. It
does not establish that the current release budget, additional low-value
headroom, future admission demand, or system service rate is optimal. The
artifact is
`results/e1u/p4z_v4_offline_selection_oracle_20260806.json`, SHA256
`d2260fba939e93ebd10d5af154248bf940c265d5e21fc9143d998bb4252f1637`.

The v4 stage audit then tested where the mechanism savings fail to become JCT.
All ACCL hard-admission observations attached to `compress_research` and
`final_report_generation` have `required_reclaim_blocks=0`; their selector-probe
time is only 2.460 ms in total. A tail-specific pressure trigger would therefore
be a no-op. The measured gap occurs after admission. Generated-token differences
explain only part of the pooled v4 tail wall-time gap.

A bounded two-cell D1 development block added engine TTFT, first/last-token,
decode, and TPOT telemetry without changing the v4 result. The first attempt is
retained as an instrumentation-failure record: both cells are valid, but
`--disable-log-stats` left timing coverage at 0/32 requests. Technical retry1
removed only that launch flag and achieved 32/32 timing coverage in both arms.
Its ACCL raw HOLD comes from one action-revoked lease followed 1.824 seconds
later by an idempotent `topk_pruned/terminal_confirmed/missing` update for the
same program and expected child. Action, victim, reclaim, workflow, scientific,
and final-state accounting remain clean, so the retry is usable only as a
development timing view; its raw HOLD and no-paper-claim boundary remain intact.

Retry1 is directional and too small for a system claim. ACCL versus Continuum
mean JCT is -2.178%, while the two task-level effects are +3.812% and -7.859%; its
output-token total is 12.836% lower. ACCL still uses fewer victims (1 versus 5),
computes 6.247% fewer prompt tokens, and computes 6.650% fewer continuation
tokens. Mean request admission wait and TTFT are higher by 564.074% and 174.608%,
concentrated in researcher requests. The post-admission tail decomposition shows:

- `compress_research`: TTFT 192.203 versus 205.600 ms, weighted TPOT 35.618
  versus 24.795 ms/token, and aggregate decode throughput 52.331 versus 58.577
  token/s;
- `final_report_generation`: TTFT 186.068 versus 248.440 ms, weighted TPOT
  20.649 versus 21.109 ms/token, and aggregate decode throughput 78.330 versus
  86.259 token/s;
- across both tail nodes, aggregate decode throughput is 64.909 versus 72.985
  token/s, 11.065% lower for ACCL; wall time per output token is 16.608% higher.

This diagnosis freezes the v5 ranking and selector score. The remaining
development question is whether immediate-deficit release leaves too little
headroom to improve admission, batching, and critical workflow progress.

#### 0.1.3 The bounded D2 development diagnostic (completed)

The completed three-arm development block used the same real-GPU pressure
geometry:

1. current ACCL, using frozen v5 ranking and immediate-deficit release;
2. the same frozen ranking plus bounded adaptive headroom, allowing additional
   release of low-value leases without changing the selector score; and
3. exact Continuum.

The D2 manifest freezes the adaptive release bound and the broad GPU-hours,
energy, and compute-amplification budgets before the first cell. Computed-token
direction is an observed tradeoff. The run records critical and off-critical
computed tokens, retained block-ms, TTFT, TPOT, active sequences, batch
occupancy, GPU utilization, GPU-seconds per workflow, energy, every workflow
stage time, actual victims, reclaimed blocks, admission wait, failure-inclusive
mean/P95 JCT, throughput, and SLO goodput.

The adaptive arm keeps the current v5 immediate-deficit subset, then may append
at most one additional lease selected with the unchanged v5 key. The additional
lease must be unarrived at action time, and its incremental reclaim is capped at
128 blocks. Confirmed live leases remain eligible so the diagnostic can measure
the bounded recomputation cost that the paper mechanism deliberately permits.
This corrects two over-restrictive development attempts: a 64-block cap excluded
an eligible extension by two blocks, then the unconfirmed-only rule excluded the
only unarrived 94-block extension. The one-extra-lease bound remains unchanged.
The preregistered runaway-cost budgets are 0.5
GPU-hour and 0.25 kWh for the complete D2 block, compute amplification at most
0.60 in every arm, and adaptive-headroom GPU-seconds/workflow and
energy/workflow at most 1.5x current ACCL. Computed-token direction does not
enter these budget checks.

Interpret this single diagnostic as follows:

- If bounded headroom increases low-value recomputation and improves JCT, P95,
  and goodput together, the missing mechanism is release-budget control.
- If computation and reclamation increase without an end-to-end improvement,
  scheduler/batching behavior or workload synchronization is the leading
  bottleneck when critical-path recomputation stays flat. If the appended lease
  later becomes a winner or fan-in dependency and critical recomputation rises,
  the negative direction also includes the measured headroom action cost.
- If current ACCL is best, treat the repaired P4z negative direction as sensitive
  to task/run variation and test the frozen current policy on new workflows.

D2 selected the frozen-ranking adaptive-headroom treatment for the P4aa
prospective matrix. P4aa then moved directly to a new real multi-workflow
workload with the three preregistered exposure conditions and compared ACCL,
fixed retention, and exact Continuum. No v4/v5 score tuning or disagreement
search intervened.

#### 0.1.4 P4aa prospective system result

P4aa contains three matched order blocks, nine fresh-server cells, three frozen
workflows per cell, 10,000 paired cluster-bootstrap draws, and seed
`2026080631`. The three arms are frozen-ranking ACCL with bounded adaptive
headroom, fixed hard retention, and exact Continuum. ACCL completes 9/9 submitted
workflows; fixed and Continuum each complete 8/9 and each retain one failed
workflow in the failure-inclusive estimand.

The fixed P1 and Continuum P2 failures are the same supervisor-side
`ConductResearch` fanout contract violation. Failure-inclusive utility retains
both outcomes, but they do not establish that ACCL's cache treatment prevents
this model-control failure. ACCL's throughput and goodput directions are
favorable in all three matched blocks, so the pooled direction does not arise
from only the two failure cells.

Raw artifact status is preserved. The P1/P3 ACCL HOLDs arise only from a global
physical-generation uniqueness check spanning separate actions; physical
generations remain unique within each action, and owner-victim, reclaimed-block,
and action counters conserve. The bounded adjudication therefore includes those
cells without relabeling their raw status. P1 fixed has raw
`final_clean=false` because the recorded failed workflow leaves a pre-reset
lease; its initial and post-reset states are clean, and the workflow remains in
the deadline-censored failure-inclusive endpoint.

The pooled endpoints are:

| Metric | ACCL adaptive | fixed | exact Continuum |
|---|---:|---:|---:|
| Valid completed / submitted workflows | 9 / 9 | 8 / 9 | 8 / 9 |
| Actual retained-owner victim generations | 18 | 0 | 46 |
| Action-attributed reclaimed blocks | 811 | 0 | 2439 |
| Admission wait P95 (ms) | 2303.180 | 3851.119 | 2898.078 |
| Failure-inclusive mean workflow JCT (ms) | 69094.749 | 69536.338 | 69898.520 |
| Failure-inclusive workflow JCT P95 (ms) | 82923.546 | 86942.944 | 84204.786 |
| Throughput (workflows/s) | 0.032433 | 0.025500 | 0.025965 |
| 75-second SLO-good workflows | 7 / 9 | 5 / 9 | 6 / 9 |
| 75-second SLO goodput (workflows/s) | 0.025226 | 0.015938 | 0.019474 |

Against fixed retention, ACCL changes mean JCT by -0.635% with paired 95% CI
`[-3.582%, +1.856%]` and P95 by -4.623% with CI
`[-21.045%, +2.385%]`. Throughput improves 27.188% with CI
`[+3.370%, +81.392%]`; SLO goodput improves 58.279% with CI
`[+3.370%, +128.401%]`.

Against exact Continuum, ACCL changes mean JCT by -1.150% with paired 95% CI
`[-6.625%, +10.633%]` and P95 by -1.522% with CI
`[-6.308%, +7.035%]`. Throughput improves 24.910% with CI
`[+1.041%, +83.493%]`; SLO goodput improves 29.536% with CI
`[+9.764%, +51.561%]`. Admission-wait P95 is lower by 20.527%, while its CI
crosses zero. These intervals support the throughput and goodput directions on
the frozen P4aa workload. Mean/P95 JCT remain favorable point estimates with
insufficient interval evidence. The effective independent sample contains only
three matched blocks; the 10,000 bootstrap draws resample those three clusters
and therefore support a scoped prospective-development result rather than a
broad population claim.

The prospective exposure audit keeps endpoint inclusion independent from the
offline mechanism labels. All 8 applied ACCL actions are auditable. Four actions
in P1/P3 satisfy all three natural-exposure conditions; P2 contains no qualifying
action. Five low-value-live recomputation events contribute 3841 computed prompt
tokens. Exposure eligibility does not imply consistent critical protection:
6/8 actions protect at least one critical candidate and 6/8 also release at least
one critical candidate. Among the four qualifying actions, two protect at least
one critical candidate and only one releases no critical candidate. P4aa
therefore establishes the intended live-recompute/critical-competition exposure
and an auditable action path; stable critical-lease protection remains an open
mechanism limitation.

The serving and cost diagnostics are:

| Metric | ACCL adaptive | fixed | exact Continuum |
|---|---:|---:|---:|
| Mean TTFT (ms) | 476.221 | 884.252 | 513.869 |
| Weighted TPOT (ms/token) | 29.764 | 27.733 | 28.406 |
| Active-sequence occupancy | 0.577576 | 0.447537 | 0.526693 |
| Batch-token occupancy | 0.000704 | 0.000522 | 0.000637 |
| Retained block-ms | 22,371,205 | 36,094,926 | 114,430,169 |
| Mean GPU utilization (%) | 92.832 | 89.379 | 92.063 |
| GPU-equivalent seconds/workflow | 29.065 | 27.670 | 28.048 |
| Energy (J/workflow) | 9126.307 | 8751.569 | 8764.645 |

Relative to Continuum, ACCL has 80.450% fewer retained block-ms, 7.326% lower
mean TTFT, 4.782% higher weighted TPOT, 9.661% higher active-sequence occupancy,
10.565% higher batch-token occupancy, 3.625% higher GPU-seconds/workflow, and
4.126% higher energy/workflow. Relative to fixed, the corresponding retained
block-ms and TTFT changes are -38.021% and -46.144%; GPU-seconds/workflow and
energy/workflow rise 5.038% and 4.282%. The enriched artifact also records every
workflow task/node stage time.

ACCL has complete token coverage: 66,975 critical, 20,611 off-critical, 3780
setup/unclassified, and 91,366 total computed prompt tokens, with compute
amplification 0.413904. Fixed and Continuum each lack token telemetry for one
failed request; their observed totals and critical/off-critical splits remain
descriptive, and exact cross-arm token/amplification contrasts are unavailable.
No endpoint conclusion depends on those incomplete token comparisons.

Every preregistered resource check passes. The post-readiness sampled service
windows total 0.231834 GPU-hour and 0.066606 kWh; model-loading time is outside
these per-treatment service measurements. ACCL GPU-seconds/workflow and
energy/workflow are 1.050385x and 1.042820x fixed; candidate compute
amplification is 0.413904 under the 0.60 cap. The baseline amplification
coverage gap is reported and does not act as a cost gate. Computed-token
direction remains ungated.

The current mainline result is partial system-utility support: frozen selection
plus bounded release budgeting converts into higher throughput and SLO goodput
within budget, while mean/P95 JCT evidence and consistent critical protection
remain unresolved. The v4/v5 selector work stays at component-evidence level.

### 0.2 Strong but scoped performance evidence already obtained

P4h is a fresh, balanced three-load result with exact Continuum and fixed-policy
comparators. At overload 3.8 workflows/s:

- ACCL versus the fixed policy: mean JCT improved 10.639%, throughput improved
  7.076%, P95 improved 14.331%, and computed tokens decreased 2.251%.
- ACCL versus exact Continuum: mean JCT improved 33.405%, throughput improved
  22.783%, P95 improved 31.831%, and computed tokens decreased 52.562%.
- Integrity and the scoped mainline signal passed. The artifact explicitly sets
  `paper_performance_claim_allowed=false` because the workload and evaluation
  range are still limited.

P4i isolates action from observe-only behavior under the same three-load frame.
At overload, action improved mean JCT by 10.183%, throughput by 15.673%, and P95
by 36.051%, while computed tokens increased 21.649%. This supports the intended
tradeoff: more low-cost computation can accompany better end-to-end progress.
It remains a scope-limited mechanism attribution and does not close the paper's
generalization requirement.

These historical results motivated the completed P4z system matrix and the P4aa
prospective matrix. P4z retains exact victim telemetry for mechanism attribution;
P4aa supplies the current matched real-workflow comparison in Section 0.1.4.

### 0.3 Latest P4z evidence

The Qwen3-8B researcher output cap is frozen at 224 tokens.

The durable v6.4 protocol-conformance artifact passed:

- 72 researcher requests completed below the 224-token cap; maximum output was
  223 and boundary-hit count was zero.
- 48 continuation edges satisfied the frozen parent-lease/reuse contract.
- Reused tokens were 61,632, new tokens were 22,640, and weighted reuse was
  73.13%.
- Initial and final state were clean at `used=0, free=total=511`.
- Artifact SHA256:
  `a39e38f2d3f780fdd2e1ed1c218567030dd17790abf3e7e56d479004dc113451`.

The subsequent fresh-server, 512-block, observe-only canary completed two real
Open Deep Research workflows and all six branches. Its scientific status is
`HOLD_P4Z_PROTOCOL`, with 50 of 52 decision checks passing. Within the six
branch leases that actually reached the pressure decision:

- v4 expected loss was 136.5504; v5 expected loss was 119.0395, a 12.8238%
  reduction.
- v4 selected one later-confirmed winner; v5 selected three branches that were
  later pruned and selected no winner.
- Posterior winner-benefit loss fell from 176.2617 ms to zero.
- v4 and v5 runtime decisions matched independent replay.
- The decision preceded both fetch evidence and final top-k selection.
- The run was observe-only and applied zero revocations. It provides selection-
  quality evidence and no action JCT, throughput, P95, or recomputation result.
- Result SHA256:
  `b58dc2a40617003bd77bf2756bf4b04cc76d0aa3438ab0574bf6130a3afe4481`.

The claim from this observe-only artifact is limited: v5 used causal online
signals to make a better victim choice than v4 among six uncertain branches.
The 12.8238% loss reduction does not establish a complete cross-layer selector
or an end-to-end performance effect. Section 0.10 later supplies single-canary
action integrity; Section 0.1.1 now supplies the completed matched system effect.

### 0.4 Lifecycle gap and its impact

All edges currently receive a 5-second physical arrival cap even though the two
fan-out/fan-in supervisor leases have a 60-second logical TTL. The one-shot
confirmed-pending renewal therefore shortened their physical lifetime:

- supervisor lease 3 expired about 7.74 seconds before the pressure decision
  and released 31 marginal blocks;
- supervisor lease 7 expired about 6.26 seconds before the pressure decision
  and released 90 marginal blocks;
- their next children were submitted about 19.94 and 25.57 seconds after those
  physical expiries, while the original logical deadlines still had about
  35.04 and 29.41 seconds remaining.

The two expiries released 121 blocks, 94.53% of the canary's 128-block admission
deficit. They materially changed the admission trajectory and removed both
critical supervisor leases from the selector's input.

The six active branch leases cover 408 unique content blocks. Keeping the two
supervisor leases would add 121 unique content blocks, producing a 529-block
counterfactual footprint. Since 529 exceeds the available 511 blocks, a gate
that requires all eight leases to coexist before selection is physically
unreachable in the target environment. The system must act at the first natural
pressure event, before that full set can form.

### 0.5 Mechanism correction

Separate lifecycle correctness from victim selection:

1. The lifecycle layer defines the live candidate set from the DAG. A lease is
   live after its source completes while an expected consumer is outstanding,
   its logical deadline has not passed, and no join, cancellation, error, or
   terminal event has closed the dependency.
2. The selection layer operates only on that live set. Under a measured block
   deficit, it chooses a feasible subset that minimizes total expected
   critical-path loss while reclaiming enough marginal physical blocks.

The lease contract should express a dependency wait class rather than a model
node name:

- `immediate_child_pending`: retain the existing 5-second arrival horizon;
- `fanout_join_pending`: retain through the bounded join wait, with the horizon
  capped by both the original logical TTL and the workflow barrier deadline;
- join admission, prune, cancel, error, and workflow terminal: release
  immediately with an auditable cause.

For the current ODR graph, supervisor turn 1 maps to `fanout_join_pending` and
the existing upper bound is 60 seconds. A longer lifecycle keeps the lease
visible to the pressure selector; it does not grant eviction immunity. When
lower-value branches cannot close the deficit, the progress fallback may still
release the feasible subset with the lowest marginal expected loss.

Start with the smallest correct implementation. First audit whether one bounded
stage-aware horizon, clamped to the original logical deadline and paired with
explicit join/cancel/terminal release, can express the contract. Add repeated,
idempotent progress-aware renewal only if the existing API cannot express that
contract or the bounded horizon produces a demonstrated stale-retention problem.
The current adapter and block pool allow only one renewal, so repeated renewal
would expand the implementation and needs its own invariants.

### 0.6 Completed workflow-baseline family and transition record

The protocol below is the frozen record for the completed B1--B6 matrix. Keep
Qwen3-8B, researcher cap 224, the frozen ODR task/corpus/seed, and the 512-block
server configuration unchanged when reproducing this result. Do not reopen this
matrix to tune a predictor, offload path, scheduler, workload, or capacity after
observing the outcome.

The completed execution followed this order:

1. Keep the completed dependency wait-class, c768, natural-pressure, and action
   canary evidence frozen. Do not tune the workload to manufacture a v4/v5
   victim difference.
2. Close only implementation gaps that can change the paper metrics: strict
   failure-inclusive workflow deadlines, request failure telemetry, exact action
   acknowledgement and reclaim accounting, unique repeat/session identity,
   explicit retention contracts for the three system arms, and exact Continuum
   victim telemetry.
3. Run focused CPU contract tests and a read-only mode/configuration preflight.
   Freeze the runner, adapter, metric, trace, SLO, and order-manifest hashes.
4. Execute the six frozen three-arm order blocks. Every cell uses a fresh server
   and the same arrival trace. The first complete block remains in the scientific
   dataset when its assigned configuration, pairing identity, workflow submit/
   drain/outcome rows, and observation interval are auditable; no separate GPU
   canary is added merely to repeat the same workload.
5. Aggregate ACCL-versus-fixed and ACCL-versus-exact-Continuum paired effects for
   the complete metric set. The final system claim is now decided from the
   effect sizes, intervals, failures, and mechanism diagnostics together.

The repaired v4 aggregate remains the negative ACCL-versus-Continuum baseline.
The offline oracle closed victim-identity tuning within the current-deficit
feasible set, D1 located a possible service-conversion gap, and D2 selected the
bounded adaptive-headroom treatment. P4aa then completed the prospective
evaluation described in Section 0.1.4. The completed v4 estimand and raw cells
remain unchanged.

#### 0.6.1 Frozen workflow-baseline matrix

The paper-facing P4z performance matrix contains three interventional arms:

- `accl_v5_action_c768`: dependency-aware hard leases and hard admission,
  `selective_episode_v5`, subset cap 8, and the frozen 5-second immediate-child /
  60-second fanout-join horizons;
- `fixed_observe_c768`: the historical strongest fixed `event_short_observe`
  contract mapped once to the already frozen P4z topology horizons, with no
  selective victim release and no outcome-based tuning;
- `continuum_v6_c768`: exact Continuum v6 soft-TTL queue preservation, program
  priority and frozen arrival claim, with hard lease/admission and selective
  ACCL action disabled.

All three arms use the same Qwen3-8B checkpoint and tokenizer, 224-token
researcher cap, 768-token `compress_research` remediation cap, ODR
task/corpus/seed, 512-block server geometry, request limits, tool outputs,
workflow order, open-loop arrival trace, priority scheduler, and 75-second SLO.
The fixed parameters come from the P4h artifact that predates P4z outcomes and
cannot be selected from these repeats. The completed offline oracle reads
post-outcome labels only after ACCL execution and reports selection loss, regret,
and counterfactual victims. It consumes no GPU arm and has no JCT, throughput,
or goodput cell. `natural_observe_c768` remains the SLO calibration artifact and
mechanism reference; it is not a fourth performance arm. v4 remains a secondary
selector ablation without performance repeats on the current same-victim trace.

Before any matrix repeat, retain the immutable arrival-trace artifact with
workflow IDs, task/corpus version, submission offsets, workflow order, tool
outputs or their hashes, tokenizer/model identity, and random seeds. Record its
SHA256 in every arm result; freeze the planned repeat count in the experiment
manifest. Every scientific arm and every repeat starts from an independently
launched fresh server with identical launch arguments, a clean initial
KV/lease state, and no synthetic `p4z_pressure` request. Replay the same trace
offsets in every matched repeat and report realized arrival lag.

Freeze six matched repeat blocks containing all six three-arm permutations:

| Block | Position 1 | Position 2 | Position 3 |
|---|---|---|---|
| B1 | ACCL | fixed | Continuum |
| B2 | fixed | Continuum | ACCL |
| B3 | Continuum | ACCL | fixed |
| B4 | ACCL | Continuum | fixed |
| B5 | Continuum | fixed | ACCL |
| B6 | fixed | ACCL | Continuum |

This yields 18 fresh-server sessions and places every arm twice in every order
position. Freeze all timeouts, bootstrap seed, failure rules, and analysis source
hash before B1. Existing single natural/v5/v4 canaries remain descriptive
mechanism evidence outside the paper performance table.

P4h and P4i remain historical scale and engineering-prior evidence. Their
workload geometry, lifecycle, policy exposure, and artifact schema differ from
P4z, so their numerical cells must not be copied into the P4z workflow-baseline
table or pooled with P4z repeats.

#### 0.6.2 Frozen event and metric contract

Use one monotonic clock domain for scheduler and workflow durations. Persist raw
request-, action-, lease-generation-, and workflow-level rows before
aggregation; include physical-block generations when exposed by the runtime.
The primary paper table and its causal audit use the following definitions:

- **Actual victim accounting:** the common primary unit is a distinct retained-
  owner victim generation. For ACCL it is a distinct applied lease generation;
  for fixed retention it is zero applied release; for exact Continuum it is the
  distinct action ID and released-owner request generation. Also report action
  count, affected programs, acknowledged releases, selector-to-applied equality,
  predicted marginal reclaimable blocks, and actual reclaimed blocks. Keep
  action, owner generation, program, distinct physical generation, owner/action
  protection edge, and reclaimed-block counts in separate fields. Different
  owners may protect the same physical generation, so cross-owner physical
  overlap is a reported diagnostic and does not duplicate the common victim
  count.
- **Per-victim causal diagnostics:** record the available ordered chain
  `decision -> release acknowledgement -> blocked-request admission change ->
  downstream child lookup -> cache miss/recompute`. Add physical-generation
  loss or reassignment when the runtime exposes it. Missing block-generation
  lineage is labeled `unattributed` and limits only a per-victim causal claim;
  it does not invalidate actual-victim accounting, aggregate recomputation, or
  the paired workflow comparison.
- **Admission wait:** primary per-request wait is
  `first_admission_mono - scheduler_add_request_mono`, where first admission is
  the first scheduler step that moves the request into execution. Report its
  pooled P50/P95 and denominator for all requests. Also report the same
  distribution conditional on requests that had at least one observed
  `kv_blocked` outcome before first admission. For each acted pressure event,
  report `target_first_admission_mono - decision_mono` as
  decision-to-admission wait, plus the pre-decision blocked duration. Requests
  that never enter execution receive
  `drain_deadline_mono - scheduler_add_request_mono` with `censored=true` in the
  failure-inclusive distribution; also report their count and an uncensored-
  only sensitivity distribution. A failed request with no scheduler-add time is
  counted as missing admission telemetry and excluded only from admission-wait
  denominators; its workflow remains in JCT, throughput, and goodput accounting.
- **Recomputation:** for each request,
  `computed_prompt_tokens = max(prompt_tokens - cached_prompt_tokens, 0)` using
  server-reported token accounting from the same tokenizer. Primary
  recomputation is the sum over continuation requests; also report all-request
  totals, cached tokens, computed tokens/request, and breakdowns by supervisor,
  researcher, wait class, workflow, and victim lineage. Compute amplification
  is `sum(computed_prompt_tokens) / sum(effective_prompt_tokens)`, where the
  denominator is the no-recompute logical-token lower bound materialized and
  hashed with the frozen workload before action repeats. Report numerator,
  denominator, and ratio together. Per-victim recomputation is reported only
  for lineages with sufficient evidence; aggregate and role-classified
  recomputation remain the primary paper metrics. Prompt and cache-token fields
  have separate available/missing counts. If either field is missing, that
  request is excluded only from computed-token aggregation; incomplete token or
  effective-token coverage makes compute amplification `NA` without removing
  the other workflow metrics from the session.
- **Workflow JCT:** `workflow_terminal_mono - workflow_submit_mono`. Report the
  failure-inclusive arithmetic mean and pooled empirical P95 across all
  submitted workflows, using the existing linear-interpolation percentile
  implementation. A workflow that fails, is truncated, is cancelled by the
  harness, or misses the frozen drain deadline receives
  `drain_deadline_mono - workflow_submit_mono` in the primary JCT distribution;
  completed-only JCT may be shown as a labeled sensitivity result.
- **Throughput:** pooled throughput is the number of valid, successfully
  terminal workflows divided by the sum of observation-wall seconds across the
  included sessions. Observation wall time starts at the first scheduled
  arrival and ends at the last terminal event or the frozen drain deadline.
  Report submitted, valid-completed, failed, truncated, and timed-out workflow
  counts with the denominator. Failures contribute zero completed workflows.
- **Workflow-JCT SLO goodput:** count a workflow only when it is valid,
  successfully terminal, and its JCT is at or below the single primary SLO
  threshold; divide that count by the same pooled observation-wall denominator
  used for throughput. Select and preregister that threshold from the frozen
  no-action workload protocol, then hash the threshold artifact before any
  action repeat. Do not inspect v5/v4/fixed/Continuum action outcomes when
  choosing it. Any threshold-sensitivity grid must also be frozen in advance,
  remain secondary and non-gating, and leave the single primary threshold
  unchanged. Failures, truncations, cancellations, and timeouts contribute zero
  SLO-good workflows.

#### 0.6.3 Frozen aggregation and uncertainty contract

The matched arrival trace/repeat is the independent comparison unit; workflows
within a repeated trace are clustered observations. Preserve each repeat cell
and its paired arm delta. For every arm, report raw counts, pooled point
estimates, per-repeat estimates, failed-run accounting, and the number of
directionally favorable ACCL pairs. For ACCL against fixed and against exact
Continuum, report absolute and percentage deltas for mean workflow JCT, pooled
empirical P95, pooled throughput, workflow-JCT SLO goodput, admission wait,
computed continuation tokens, and compute amplification.

Compute 95% percentile confidence intervals with a paired cluster bootstrap:
resample matched repeat/order blocks with replacement, keep every workflow and
failure row within its sampled block, recompute the pooled metric and paired
delta on every draw, and take the 2.5th and 97.5th percentiles. Freeze the draw
count, seed, pairing keys, percentile implementation, and missing/failure rules
in the hashed analysis manifest before execution. Report intervals even when
they cross zero. Do not convert canary rows, individual workflow rows, or
post-hoc-selected subsets into independent replicates.

The completed lifecycle/selector observe gate was assessed with the following
mechanism checks. They bound that selector claim and do not gate the three-arm
system matrix after the completed conformance and action evidence:

- the scheduler candidate set exactly equals the leases that are live under the
  recorded DAG lifecycle at the decision time;
- every missing lease has a prior, valid join/cancel/error/terminal release;
- candidate snapshot, scheduler input, runtime v4/v5, and independent replay
  agree;
- decision inputs contain no fetch or final top-k information from the future;
- when a low-value branch-only subset can close the measured deficit, v5
  protects the fan-in lease and every later-confirmed winner;
- the selected subset has enough marginal reclaimable blocks to close the
  deficit; and
- no OOM, failed request, unexpected truncation, or unauditable lifecycle event
  occurs before the decision.

An ACCL action is mechanism-valid when the applied victims equal the selector
output, attributed reclaim for that applied set closes the measured deficit, the
release is acknowledged, admission progress is observed, and the final KV/lease
state is auditable. Global free-block change in the same scheduler step is a
diagnostic because concurrent allocations and releases can affect it. Missing
physical-generation lineage limits only the per-victim causal subclaim.

The system-performance matrix advances when each arm used its frozen retention
contract and the primary failure-inclusive rows are available. It has no
victim-difference prerequisite. An actual victim-set contrast remains necessary
only for a causal v5-versus-v4 selector-performance comparison; the current
same-victim result keeps that secondary comparison on HOLD.

### 0.7 Stop rules preserved from the completed v4 result

- Keep the completed v4 224-token cap, 512-block capacity, workload, SLO, value
  model, deficit threshold, decision rule, and raw artifacts immutable.
- Preserve an invalid cell, identify the treatment-impacting cause, and permit
  one bounded clean replacement under an explicit source ledger. B2 fixed has
  used this path; repeated retries to obtain a favorable metric are prohibited.
- A new policy adjustment belongs to a separate development manifest. Freeze its
  pre-outcome rule before execution and validate it on a new workflow manifest;
  do not overwrite or relabel the repaired v4 result.
- If a format or final-state counter discrepancy leaves the raw causal event
  chain reconstructable, separate it from action preflight instead of rerunning
  the scientific workload.
- If the bounded fan-in horizon creates pressure before any decision-quality
  branch signal is available, treat that as a real mechanism limitation. Audit
  progress-aware renewal or a bounded wait action without increasing capacity.
- If lifecycle-complete v5 evicts a critical supervisor or winner while a
  feasible low-value subset exists, stop performance expansion and repair the
  value/guard semantics.
- If v5 action has no victim contrast versus v4, retain the scoped selector HOLD
  and keep the system comparison focused on ACCL, fixed, and exact Continuum.
- A failed, truncated, timed-out, or OOM workflow remains in the
  failure-inclusive estimand with its frozen drain deadline. Invalidate only an
  affected session whose assigned arm/configuration changed, whose observation
  interval or pairing identity is contaminated, or whose workflow submit,
  drain, and outcome fields cannot support failure-inclusive JCT. Missing
  request-level admission or token subfields affect only their corresponding
  metric denominators. Preserve an invalid session and perform one bounded
  root-cause repair before resuming the frozen order.
- Do not gate execution on the sign of a single canary, a minimum victim count,
  exact global free-block delta, or a confidence interval excluding zero. These
  are reported outcomes and diagnostics.
- Do not require fewer computed tokens, preserved Continuum recomputation
  savings, or fewer victims as an advancement condition. Treat the action cost as
  unacceptable only when a preregistered GPU-hours, energy, or
  compute-amplification budget is exceeded.

### 0.8 Current evidence ladder

- **Historical scale evidence:** P4h/P4i show scope-limited overload and action
  effects under their own frozen protocols. They inform expected magnitude and
  implementation risk, while remaining outside the P4z baseline dataset.
- **Selection component evidence:** the existing branch-only P4z observe canary
  supports lower v5 selection loss than v4 among its six visible branches. It
  provides no applied-victim or performance cell.
- **Completed lifecycle evidence:** dependency-aware lifecycle produced the
  audited expected-live candidate set at the natural pressure event under 512
  blocks, with runtime/replay and lifecycle reconciliation recorded in the
  c768 conformance and canary artifacts.
- **Action-integrity component evidence:** the completed fresh v5/v4 canaries show
  selector-to-applied-victim conservation, acknowledged 55-block reclaim,
  admission progress, workflow completion, and clean final state. Their common
  victim leaves the v5 increment unidentified and does not remove their ACCL
  action-integrity evidence.
- **Completed paper workflow-baseline evidence:** the preregistered six order
  blocks now populate ACCL, fixed, and exact-Continuum performance cells for
  actual victims, admission wait, observed recomputation, mean/P95 workflow JCT,
  pooled throughput, and workflow-JCT SLO goodput. The final aggregate reports
  failure-inclusive estimates and paired 95% confidence intervals with complete
  token telemetry. It records a large action/recomputation contrast and a
  negative mean-JCT comparison against exact Continuum. The completed offline
  oracle adds constrained victim-identity evidence without an interventional
  performance cell.
- **Completed development bridge:** D2 froze the v5 ranking, tested bounded
  adaptive headroom with complete system telemetry, and selected the prospective
  ACCL treatment without reopening selector-score tuning.
- **Completed prospective system evidence:** P4aa supplies nine fresh-server
  cells across three matched order blocks. Its paired intervals support higher
  throughput and SLO goodput against fixed retention and exact Continuum; its
  mean/P95 JCT intervals cross zero. The action audit confirms natural
  low-value-live-recompute and critical-competition exposure while showing mixed
  critical protection. This is the current paper-facing endpoint and mechanism
  boundary.

### 0.9 Historical CPU checkpoint, superseded by Section 0.10

This subsection records the pre-c768 implementation checkpoint. Section 0.10
completed its conformance, natural-pressure, action, and 75-second SLO steps.
At that historical checkpoint, the execution entry was the three-arm baseline
implementation and CPU preflight in Section 0.6, followed by B1 after the matrix
manifest and new source hashes were frozen.

- The adapter now carries `immediate_child_pending` and
  `fanout_join_pending` through the lease lifecycle. Immediate-child retention
  remains five seconds. Fan-out/join retention is bounded by the original
  logical deadline and workflow barrier, supports the existing single bounded
  renewal, releases on the recorded closing event, and provides no eviction
  immunity. Responses expose the exact scheduler request ID and measured
  KV-blocked state.
- The workflow runner has frozen `natural-observe`, `v5-action`, and `v4-action`
  modes, replays the immutable open-loop arrival trace, records request/action/
  lease/workflow rows before aggregation, enforces the frozen workflow deadline,
  and keeps failures and missing token telemetry visible. Action conservation
  requires unique selector, applied, terminal, and acknowledged lease IDs,
  prediction-to-actual reclaim equality, deficit closure, and target admission.
- The aggregation module implements distinct applied-victim accounting,
  failure-inclusive and uncensored admission wait, continuation/all-request
  recomputation, failure-inclusive mean/P95 workflow JCT, pooled throughput,
  workflow-JCT SLO goodput, per-repeat estimates, exact paired deltas, and paired
  cluster bootstrap intervals. Missing request token telemetry leaves compute
  amplification undefined instead of imputing zero.
- At this historical point the primary SLO was unset. Section 0.10 subsequently
  froze it at 75 seconds from the c768 no-action natural-observe artifact.
- Focused CPU verification passed: 16 adapter lifecycle/telemetry tests and 57
  runner/metric tests. Ruff and Python syntax checks passed for the P4z runner,
  aggregation module, and their tests.

The source hashes listed for this checkpoint remain historical. Section 0.1.1
and the final aggregate now supersede this pre-B1 state.

### 0.10 c768 remediation and action-gate result

The preserved v4 failure was isolated to `compress_research`: request
`p4z-w0-0014` reached the frozen 512-token output boundary and returned
`finish_reason=length`. The remediation adds c768 modes that change only this
node's output cap from 512 to 768. Qwen3-8B identity, researcher cap 224,
workload, arrival trace, value model, scheduler rules, and the 512-block server
geometry remain unchanged. Legacy modes retain their original cap.

One unrelated scheduler-status failure occurred during the first c768 natural
run when a PREEMPTED request re-entered the first-admission observer. The live
adapter now skips PREEMPTED resume allocations in that observer; fresh WAITING
admissions retain all causal and scientific checks. Focused regression coverage
passed, and the superseding protocol records the narrower first-admission
scope.

Fresh-server c768 conformance passed all 15 checks for natural, v5, and v4.
Their SHA256 values are respectively
`4312780e71f383dad8bda77531dfc8448257522939b5d9d8613a6b203751166e`,
`71cfdc1db38ccee500257bc37bf1948282f59aaf87f4c18b6f3d6d43b5176bbd`,
and `7c0bc6d55892fccbeb78ec2f4f017a30662377d776bc90ba2475c64745e88b48`.
The three canaries then reached `GO_NATURAL_OBSERVE_C768`,
`GO_V5_ACTION_C768`, and `GO_V4_ACTION_C768`. All six workflows completed;
scientific status and final state were clean. Compression outputs were
`732/369`, `420/379`, and `356/479` tokens, all with `finish_reason=stop` and
zero truncations. This closes the 512-token boundary failure.

Both action policies applied and acknowledged one exact lease victim, reclaimed
55 blocks, and admitted the pressure target. Both selected the same semantic
victim: the `grid-long-duration` `sodium-2024` branch at planner rank 2,
identity `05308c8837bc`. Within each canary, independent v4/v5 replay also chose
that same branch. The action mechanisms are valid, while the required
v5-versus-v4 treatment contrast is absent.

The frozen workflow metric implementation gives the following descriptive
single-canary values. They remain outside the paper performance table.

| Metric | No action | v5 action | v4 action |
|---|---:|---:|---:|
| Actual victims | 0 | 1 | 1 |
| Admission wait P95 (ms) | 664.082 | 652.433 | 2189.345 |
| Continuation computed prompt tokens | 11255 | 11035 | 10697 |
| Failure-inclusive mean workflow JCT (ms) | 70047.601 | 71353.276 | 62022.080 |
| Failure-inclusive workflow JCT P95 (ms) | 70811.133 | 71535.413 | 64714.210 |
| Throughput (valid workflows/s) | 0.028210 | 0.027934 | 0.030744 |
| 75-second SLO goodput (workflows/s) | 0.028210 | 0.027934 | 0.030744 |

The no-action P95 rounding rule again fixes the primary workflow-JCT SLO at
75 seconds. The c768 calibration artifact SHA256 is
`b9556b338ad169f50597578ee37eb58749064f7223fc2fdf376ed0bc315c47c5`.

The preserved gate-decision artifact correctly stops paired v5/v4 performance
estimation: the current workload does not identify an incremental selector
treatment when both policies apply the same victim. Its SHA256 is
`7fc4377c6ec52bc36544f282e3d5b9f7e12cbb98ff484de30fb048fb01885599`.
Its additional prohibition on fixed/Continuum execution was superseded by the
Section 0.1 claim hierarchy. The completed system matrix confirms that assigned
retention and revocation contracts remain identifiable without a v4/v5 victim
difference. The component gate remains `HOLD_V5_V4_SELECTOR_PERFORMANCE`. The
later P4aa result supersedes the prior system-gain HOLD with
`SUPPORT_RATE_ENDPOINTS_HOLD_JCT_GAIN`, as specified in Section 0.1.4. The
completed P4z workload, capacity, token caps, value model, decision rule, and raw
artifacts remain frozen.

## 1. Research Mainline

### Problem setting

Online multi-Agent workflows repeatedly alternate between LLM generation and
tool execution. A completed turn leaves an Agent continuation cache that may be
reused by the next turn. Continuum protects this cache with a tool-time TTL and,
after the continuation arrives, can preserve it while the request remains in the
waiting queue. Protection avoids prefill or reload, but retained blocks may also
reduce admission capacity under GPU KV pressure.

The current evidence indicates three operating regimes:

1. Below saturation, eviction pressure is weak and retention has little value.
2. Near the capacity knee, retention can avoid substantial recomputation and
   reduce workflow completion time.
3. Under overload, retained blocks may reduce admission progress; computed
   tokens can fall while mean and tail JCT rise.

### Central research question

> In online multi-Agent serving, can admission-critical continuation leasing
> use online workflow criticality to spend bounded off-critical recomputation,
> protect high-value continuation KV, and improve failure-inclusive mean/P95 JCT,
> throughput, and SLO goodput relative to fixed retention and exact Continuum
> under real GPU KV pressure?

### Scope

- One RTX 4090 and one Qwen3-8B model.
- Online, open-loop, concurrent multi-Agent workflows.
- Cache object: Agent continuation cache.
- Primary objective: mean workflow JCT.
- Co-reported outcomes and cost budgets: P95 JCT, completed workflows/s, SLO
  goodput, critical/off-critical computed tokens, retained block-ms, GPU KV and
  batch occupancy, GPU-hours, energy, compute amplification, and scheduler
  progress. Computed-token direction has no hard guardrail.
- Primary mechanism modifies continuation-cache retention and revocation only.
- Global Agent admission, complete queue reordering, multi-GPU placement, and
  semantic block compression remain outside the primary contribution.

## 2. Current Evidence and Boundaries

### Established local evidence

- E1j used nine controlled workflows, `max_num_seqs=1`, real local tools, and
  evictable pressure. A bounded arrival-to-admission claim reduced mean workflow
  JCT from 876.77 ms to 821.17 ms, a mean relative improvement of 6.21%.
- E1j reduced continuation computed tokens from 37,408 to 26,224, a reduction
  of 29.9%. The token reduction refers only to continuation computation.
- E1t showed a load-dependent sign change. Per-tool protection improved
  throughput by 2.524% at the less saturated setting and reduced it by 0.564%
  at the heavier setting, while still saving computed tokens.
- E1u-0 v1 located a sharp transition between 2.5 and 3.3 workflows/s. At 3.3
  workflows/s, protected arms computed fewer tokens than unprotected LRU but
  had higher mean JCT and much larger continuation queue P95.
- E1u-0 v2 completed the frozen 3.8 workflows/s extension. It estimated capacity
  at 2.525 workflows/s and mechanically froze 1.0, 2.5, and 3.8 workflows/s as
  sub-saturation, knee, and overload. The 3.8 point is 1.505x capacity.
- P4b v2 captured exact hard-lease lifecycle and admission observations for
  eight overload sessions. All integrity checks passed: 26,816 lease-event
  rows, 2,046 admission-observation rows, closed lineage, quiescent final state,
  exact counter conservation, stable source hashes, and zero prediction
  mismatches.
- Holding source selection and source TTL fixed, increasing only the
  post-arrival cap from 50 to 1000 ms reduced continuation computation by
  6,736 tokens (17.4%) while worsening pooled mean JCT by 7.14%, P95 by 4.80%,
  and throughput by 1.30%. This establishes that cache benefit and admission
  cost coexist under the selected overload geometry.
- The coarse action probe executed 23 exact admission flips, revoked 30 leases,
  reclaimed 1,979 blocks, and admitted every triggering request in the same
  scheduler step. This validates action feasibility under real GPU pressure.

### Evidence limitations

- E1j primarily validates a physical lease handoff. Continuum v6 already
  contains queue-preserving pin semantics, so this result is baseline and
  mechanism evidence.
- In E1j, `max_num_seqs=1` was an immediate admission constraint. Releasing KV
  could not create another sequence slot, so much of the protected residency
  may have had little immediate admission cost.
- E1u-0 still lacks exact scheduler counterfactuals; P4b supplies that missing
  mechanism evidence only for the 3.8-workflows/s development overload.
- P4b has two balanced technical repeats of the same 15 workflows. The
  hard-1000 versus hard-50 JCT direction and the coarse-action direction both
  reverse across repeats, so pooled performance values are descriptive.
- The action arm improved pooled mean JCT by 20.57% versus its logical-oracle
  parent, yet repeat 0 worsened by 3.86% and repeat 1 improved by 34.96%.
  Recompute rose by 12.08%, exceeding the 5% budget. It also improved mean JCT
  by only 1.09% versus hard-50 while adding 5.83% computation. The frozen
  decision is `HOLD_NO_COARSE_ACTION_HEADROOM`.
- The logical-oracle arm is not a valid performance upper bound in this run.
  Five continuation leases that renewed under hard-1000 expired before renewal
  under the oracle arm, accounting exactly for the net 4,576-token cache loss.
  Client submission occurred 3.07--6.97 ms after output delivery, while the
  scheduler-side lease lifecycle exposed 50.75--196.03 ms delays. The missing
  interval between lease acquisition, output delivery, and scheduler
  `add_request()` is a pre-arrival timing confound.
- Repeat 1 contains a long head-of-line pressure episode: two requests account
  for 1,005 of 1,071 oracle admission observations. Workflows with unchanged
  token counts explain 70.3% of the repeat's JCT difference. The current pooled
  action gain therefore cannot be attributed solely to saved recomputation or
  revocation.
- The trace links each action to exact victim leases and same-step admission,
  but does not record physical overwrite and child block-generation lookup.
  It cannot yet establish a per-victim `release -> eviction -> miss` chain.
- Exact Continuum, fresh-workflow generalization, steady-state overload, and a
  critical-path-aware selective policy remain unevaluated.

## 3. Improved Mechanism: ACCL

ACCL stands for Admission-Critical Continuation Leasing.

### Phase decomposition

1. `PRE_ARRIVAL`: reuse time and occurrence remain uncertain. Use a bounded
   tool-time TTL based on reuse probability and miss cost.
2. `ARRIVED_NONCRITICAL`: the continuation has arrived, and retaining its cache
   does not currently alter admission feasibility. Continue protection without
   charging generic queue time as a causal cost.
3. `ARRIVED_CRITICAL`: releasing the protected cache would admit waiting work,
   increase the feasible batch, or close a KV-block deficit. Accumulate lease
   debt or consider the object for value-aware revocation.
4. `ADMITTED_OR_REVOKED`: release the claim after first admission, cancellation,
   terminal completion, or a safety revocation.

### Admission-critical accounting

For lease i at scheduling time t:

```text
M_i(t) = physical blocks that become evictable if lease i is revoked
A_i(t) = whether those blocks change current admission feasibility
R_i    = exposed miss cost = min(prefill cost, CPU reload cost)
         + continuation critical-path penalty
```

Only `A_i(t) > 0` creates a causal admission charge. A conceptual debt is:

```text
D_i(t + dt) = D_i(t) + A_i(t) * M_i(t) * lambda(t) * dt
```

`lambda(t)` represents the latency price of a scarce KV block. The first
implementation should avoid a fragile learned shadow-price model. It can trigger
only when the scheduler is KV-blocked and rank candidate victims by:

```text
retention_density_i = R_i / max(M_i, 1)
```

Revoke the lowest-density leases until the observed block deficit closes. Add
hysteresis and a bounded claim deadline to prevent oscillation and abandonment.

### Correctness details

- Use marginally reclaimable physical blocks rather than nominal claimed blocks.
  Shared prefix blocks, active references, and overlapping leases can make
  revocation release zero effective capacity.
- Record the actual blocking dimension: sequence slots, token budget, KV blocks,
  running decode, or another scheduler constraint.
- Preserve the engine's request order in the primary design. ACCL chooses cache
  victims and does not become a global request scheduler.
- A deadlock/progress fallback must release enough protected blocks for at least
  one feasible waiting request.
- CPU offload is a secondary action after the GPU-only mechanism passes. Under
  offload, `R_i` uses the lower exposed cost of reload and recomputation and must
  include PCIe contention.

### Role of machine learning

ML is optional and subordinate to the safety controller. Candidate prediction
targets are continuation reuse probability, exposed miss cost, initial lease
budget, or admission-critical probability. The final keep/revoke action remains
bounded by deterministic progress and debt rules. Add ML only after a
development oracle demonstrates residual headroom over the pressure heuristic.

## 4. Literature Map and Candidate Citations

All novelty claims are search-bounded to the sources checked by 2026-07-31.
Preprints must be described as preprints unless publication status is separately
verified.

### Core citations

- **[C1] Continuum**: Li et al., *Continuum: Efficient and Robust Multi-Turn
  LLM Agent Scheduling with KV Cache Time-to-Live*, arXiv:2511.02230v6, 2026.
  Direct baseline for TTL, program-level FCFS, queue-preserving pin, and reactive
  deadlock victim selection. https://arxiv.org/html/2511.02230
- **[C2] InferCept**: Abhyankar et al., *INFERCEPT: Efficient Intercept Support
  for Augmented LLM Inference*, ICML 2024. Supports preserve/discard/swap and
  GPU space-time waste modeling.
  https://proceedings.mlr.press/v235/abhyankar24a.html
- **[C3] Concur**: Chen et al., *Concur: Proactive Agent-Level Admission Control
  for Efficient Agentic Batch Inference*, arXiv:2601.22705, 2026. Strong baseline
  for cache-pressure feedback and Agent-level AIMD admission; its stated setting
  emphasizes offline agentic batch inference. https://arxiv.org/html/2601.22705
- **[C4] MARS**: *MARS: Efficient, Adaptive Co-Scheduling for Heterogeneous
  Agentic Systems*, arXiv:2604.26963, 2026. Covers global co-scheduling, pinned
  context reclamation, and warm-resume benefit versus opportunity cost.
  https://arxiv.org/html/2604.26963
- **[C5] AugServe**: *AugServe: Adaptive Request Scheduling for Augmented Large
  Language Model Inference Serving*, arXiv:2512.04013, latest checked version in
  2026. Covers state-aware value density and dynamic capacity from free plus
  reclaimable memory. https://arxiv.org/html/2512.04013
- **[C6] TokenCake**: Bian et al., *TokenCake: A KV-Cache-centric Serving
  Framework for LLM-based Multi-Agent Applications*, arXiv:2510.18586, first
  submitted in 2025 and latest checked version v3 in 2026. Supports
  tool-window-aware GPU/CPU offload and the condition that offload should enable
  waiting work. https://arxiv.org/html/2510.18586

### Prediction, sharing, and block-value citations

- **[C7] CacheWise**: Tiwari et al., *CacheWise: Understanding Workloads and
  Optimizing KVCache Management for Efficiently Serving LLM Coding Agents*,
  arXiv:2606.16824, 2026. Direct overlap with contextual tool-time prediction
  using tool names, arguments, and execution context.
  https://arxiv.org/html/2606.16824
- **[C8] AsymCache / Multi-Segment Attention**: *Multi-Segment Attention:
  Enabling Efficient KV-Cache Management for Faster Large Language Model
  Serving*, arXiv:2606.02964, 2026. Covers block-level asymmetric recomputation
  cost and identifies block/program co-design as future work.
  https://arxiv.org/html/2606.02964
- **[C9] Preble**: Srivatsa et al., *Preble: Efficient Distributed Prompt
  Scheduling for LLM Serving*, arXiv:2407.00023, 2024. Supports shared-prefix
  scheduling and reuse-aware eviction cost. https://arxiv.org/abs/2407.00023
- **[C10] PBKV**: Zheng et al., *Efficient Serving for Dynamic Agent Workflows
  with Prediction-based KV-Cache Management*, arXiv:2605.06472, 2026. The
  system is named PBKV. It is relevant to predicted future invocation,
  cross-workflow aggregation, and hierarchical eviction.
  https://arxiv.org/html/2605.06472

### Theoretical and implementation citations

- **[C11] Rental Caching**: Khare and Young, *Caching with Rental Cost and
  Zapping*, arXiv:1208.2724, 2012. Provides the online rental-cost/retrieval-cost
  formulation. https://arxiv.org/abs/1208.2724
- **[C12] Learning-Augmented Ski Rental**: Zhang et al., *Learning-augmented
  Online Algorithm for Two-level Ski-rental Problem*, arXiv:2402.06715, 2024.
  Supports combining prediction consistency with worst-case robustness.
  https://arxiv.org/abs/2402.06715
- **[C13] vLLM NIXL KV Cache Lease Renewal**, vLLM design documentation, 2026.
  Engineering analogue for renewing cache leases while a request is queued and
  reclaiming after liveness loss. Cite as implementation documentation.
  https://docs.vllm.ai/en/v0.26.0/design/nixl_kv_cache_lease/

## 5. Experimental Plan

### P0: Baseline and instrumentation audit

Status: partially complete; mandatory before performance claims.

1. Verify that the local baseline reproduces Continuum v6 queue preservation,
   program FCFS, and pressure fallback. Keep the current bounded 1000 ms claim
   as a separate baseline.
2. Add scheduler telemetry for blocking reason, required blocks, free blocks,
   evictable blocks, protected blocks, sequence slots, token budget, and active
   batch state.
3. Add a side-effect-free counterfactual query: whether revoking a lease would
   change admission and how many physical blocks would become evictable.
4. Add claim-level critical and noncritical protected block-ms, revocation
   reason, and admission outcome.

P4b completed the exact hard-lease lifecycle, all-request admission probe,
all-active-lease counterfactual, action conservation, and same-step outcome
parts. Remaining P0 work is exact Continuum parity, client-to-scheduler timing,
per-victim subset counterfactuals, physical overwrite/lookup lineage, and
critical versus noncritical protected block-ms.

### P1: Complete load calibration

Status: complete within the frozen development scope.

E1u-0 v2 preserved the v1 HOLD record, added only the frozen 3.8-workflows/s
point, and passed all integrity and span gates. The mechanically selected loads
are 1.0, 2.5, and 3.8 workflows/s. Calibration does not support policy claims.

### P2: Low-cost physical bottleneck audit

Status: overload admission-bottleneck subgate passed; cross-regime audit pending.

Recommended canary: three load regimes x three post-arrival policies x two
balanced repeats = 18 sessions. Policies are no claim, bounded 1000 ms claim,
and exact Continuum queue preservation. Use the 15 development workflows.

Mandatory advance conditions, to freeze before execution:

- lifecycle and balance checks pass;
- overload produces a sufficient number of KV-blocked scheduling events;
- some protected leases have positive marginal reclaimable blocks;
- revoking those leases changes counterfactual admission in enough events for
  a policy to act;
- the measured JCT conflict aligns with admission-critical protected residency.

Suggested futility thresholds: at least 30 admission-critical events across the
audit and at least 5% of protected block-ms classified as admission-critical.
Treat these as pragmatic development gates, not population claims.

P4b exceeded the event-count gate and showed 23 exact cases where releasing
active leases changed KV admission and the request entered immediately. This is
sufficient to continue mechanism development at overload. It does not replace
the planned three-regime comparison or establish how often the conflict occurs
outside this finite burst.

### P3: Lease-response and oracle-headroom gate

Status: paused behind the pre-arrival timing rescue.

Run the static cap response only after P2 passes. Candidate caps remain 0, 50,
100, 250, 500, and 1000 ms; include exact Continuum as an additional comparator
or explicitly justify its exclusion. Select caps on development workflows only.

The historical P3 rule advanced ACCL when a load-aware development oracle
improved the strongest fixed baseline by at least 2% equal-load-weighted mean
JCT, produced a non-increasing continuation-token outcome, kept aggregate P95
degradation within 1%, and kept every load's mean-JCT degradation within 1%.
Section 0 supersedes these directional gates for current development: computation
is evaluated through the preregistered cost budgets and complete system utility.

The 50-versus-1000 ms factorization confirms a material recomputation/admission
tradeoff, but its repeat directions differ. The current logical-oracle arm also
violates dominance because initial 20 ms leases can expire before the child is
visible to the scheduler. Do not use P4b's oracle comparison to decide P3
headroom until that race is removed or explicitly modeled.

### P4: Implement and prospectively test ACCL

Status: coarse action probe complete with HOLD; selective policy not started.

Start with a rule-based whole-request controller:

1. trigger only on KV-blocked scheduling;
2. identify leases with positive marginal reclaimability;
3. rank by exposed miss cost per reclaimable block;
4. revoke enough low-density leases to close the block deficit;
5. apply hysteresis, deadline, cancellation cleanup, and progress fallback.

Compare no claim, exact Continuum, best fixed cap, ACCL, and a development
oracle. Use fresh workflows for the prospective result. Report results by load
and overall; do not pool away a load-specific harm reversal.

`revoke_all_on_flip_v1` is retained as a mechanism probe only. It proves exact
same-step admission recovery, while its 12.08% recompute increase and opposing
repeat directions fail the action gate. The next controller must choose a
minimum-loss subset of physical lease generations and include downstream
criticality; another coarse-action rerun has low information value.

### Historical next gate: pre-arrival timing rescue (completed and superseded)

This subsection records the 2026-08-01 checkpoint. Section 0 contains the
current gate and must be followed for new work.

Before selective victim work, run a four-session development gate at 3.8
workflows/s with the same 15-workflow order, the 17-source logical-oracle set,
`observe_only`, and a fixed 1000 ms post-arrival cap. Compare 20 versus 250 ms
pre-arrival grace in AB/BA order, with prefix reset, quiescence checks, and an
independent engine block or explicit washout for each pair.

Record source completion, lease acquisition, engine-output visibility, client
child submission, scheduler `add_request()`, renewal/expiry, pressure episode,
and final child cached tokens under one lease ID. The gate is informative when
250 ms substantially restores renewal for the five failed edges and removes
most of the 4,576-token anomaly. Treat JCT as directional in this four-session
gate. If renewal is restored while JCT remains unstable, cross workflow order
and arm order independently before attributing performance to the policy.

Only after this gate should P4 add per-lease marginal generation sets and rank
victims by expected downstream recomputation and workflow slack. A small shared-
generation micro-canary can then validate joint reclaimability separately from
the main pressure experiment.

### P5: Optional ML augmentation

Proceed only when ACCL leaves measurable oracle regret. Train on a development
split and test on unseen workflows. Compare:

- rule-based ACCL;
- ACCL plus contextual estimator;
- prediction-only action policy as a diagnostic arm;
- oracle.

Drop ML from the main claim if it improves mean JCT by less than 1% over the
rule-based controller, fails tail guardrails, or does not close meaningful
oracle regret.

### P6: Extensions after the primary mechanism passes

- CPU offload: choose keep, offload, or drop using measured PCIe contention.
- Shared-prefix stress test: charge only marginally reclaimable physical blocks
  and report overlapping lease/fan-out behavior.
- Sensitivity: 128/256/512 effective KV blocks, multiple `max_num_seqs` values,
  different arrival burstiness, context sizes, and recomputation costs.
- Overhead: scheduler decision time, telemetry overhead, and metadata memory.

## 6. Stop and Pivot Rules

- If waiting is dominated by sequence slots or token budget and lease revocation
  rarely changes admission, stop ACCL for this workload geometry.
- If the development oracle has less than 2% JCT headroom over the strongest
  fixed baseline, stop adaptive lease development.
- If a 250 ms pre-arrival grace does not substantially restore the five failed
  renewals, pause policy comparison and repair the arrival-edge semantics or
  telemetry before further GPU sweeps.
- If the timing-rescued oracle lacks stable headroom over hard-50 after arm and
  workflow order are independently crossed, stop selective revocation work and
  preserve the admission/recomputation tradeoff as the main boundary result.
- If exact Continuum removes the observed JCT reversal, report the prior result
  as a baseline-implementation mismatch and reassess the contribution.
- If ACCL reduces recomputation but worsens JCT or P95 after balancing and fresh
  evaluation, preserve the boundary result and pivot to Agent-level admission
  control or transfer-contention management.
- If rule-based ACCL succeeds and ML adds little value, publish the mechanism
  without an ML headline.

## 7. Claim Hierarchy for a Future Paper

1. Characterization claim: queue duration alone is an invalid proxy for the
   opportunity cost of protected continuation KV; only admission-critical
   residency can cause immediate scheduling externality.
2. Mechanism claim: ACCL detects admission-critical protected cache and revokes
   low-value leases by online workflow criticality and marginal recomputation
   cost, using an adaptive release budget to protect critical progress.
3. Performance claim: on the frozen P4aa workload, ACCL pays bounded recomputation
   and improves throughput and SLO goodput relative to fixed retention and exact
   Continuum. Mean/P95 JCT point estimates are favorable, while their paired
   intervals leave the latency-gain claim unresolved.
4. Optional prediction claim: a contextual estimator reduces residual regret
   under a deterministic safety wrapper.

## 8. Suggested Paper Title

**Admission-Critical Continuation Leasing for Online Multi-Agent LLM Serving**

Alternative:

**Beyond Tool-Time TTL: Reclaimability-Aware Continuation Cache Leases under GPU
KV Pressure**

## 9. New-Conversation Introduction

Use the following text in a new Codex conversation:

```text
[$academic-research-suite](/home/data/25_oyzx/.codex/skills/academic-research-suite/SKILL.md)
请使用 academic-research-suite 的 experiment-agent 工作流，继续推进
`/home/data/25_oyzx/cagent-work/ML-TTL` 的 ACCL 主线研究。

当前论文主问题已经冻结：在真实 GPU KV 压力下，ACCL 能否利用在线 workflow
criticality，付出有界的非关键路径重算，保护高价值 continuation KV，并相对 fixed
retention 和 exact Continuum 降低 failure-inclusive mean/P95 JCT、提高 throughput
与 SLO goodput。computed tokens 不设方向性硬要求；只有 GPU-hours、能耗或 compute
amplification 超过预注册预算时，计算代价才不可接受。victim、reclaim 和 recompute
是作用路径与代价诊断，不能单独构成机制成功。

完整 action utility 为：

`admission/queueing/critical-progress benefit - critical-path recomputation latency
- action overhead - added GPU compute cost`。

先完整阅读以下内容：

1. `/home/data/25_oyzx/cagent-work/ML-TTL/docs/e1/ACCL_RESEARCH_HANDOFF_20260731.md`
2. 该 handoff 的 `0. 2026-08-06 Current Checkpoint`，并将其作为当前主线和
   证据边界；后续历史状态与 Section 0 冲突时，以 Section 0 为准。
3. `/home/data/25_oyzx/cagent-work/ML-TTL/results/e1u/p4aa_prospective_matrix_result_v1_20260806.json`
4. `/home/data/25_oyzx/cagent-work/ML-TTL/results/e1u/p4aa_prospective_enriched_result_v1_20260806.json`
5. `/home/data/25_oyzx/cagent-work/ML-TTL/results/e1u/p4aa_prospective_matrix_v1_20260806.json`
6. 只在核验 provenance、failure 或机制 action 时读取
   `results/e1u_p4aa_prospective_v1_20260806` 下的对应 raw artifact。P4z、D1、D2
   保留为前置证据和开发记录，不重新展开 v4/v5 分歧。

必须保留的当前证据边界：

- P4aa 已完成 3 个 matched order block、9 个 fresh-server cell。ACCL、fixed、
  Continuum 分别 valid-complete 9/9、8/9、8/9；两个 baseline 各有 1 个 failed
  workflow，均保留在 failure-inclusive 端点。
- 两个 baseline failure 均为同型 `ConductResearch` fanout contract violation，
  不能归因为 ACCL 缓存策略避免了该控制流错误。throughput/goodput 在 3/3 matched
  blocks 中均对 ACCL 有利；独立 cluster 仍只有 3 个，结论限于当前 frozen workload。
- P1/P3 ACCL raw HOLD 只来自跨 action physical-generation global-uniqueness
  检查；within-action uniqueness 与 owner-victim/reclaim/action 守恒。P1 fixed raw
  `final_clean=false` 来自失败 workflow 的 pre-reset lease，initial/post-reset clean。
  这些状态原样保留，并通过 Section 0.1.4 的 bounded adjudication 纳入。
- ACCL/fixed/Continuum pooled mean JCT 为 69.095/69.536/69.899 秒，P95 为
  82.924/86.943/84.205 秒，throughput 为 0.032433/0.025500/0.025965 workflows/s，
  SLO goodput 为 0.025226/0.015938/0.019474 workflows/s。
- 相对 fixed，ACCL mean/P95 point delta 为 -0.635%/-4.623%，95% CI 均跨 0；
  throughput/goodput 提高 27.188%/58.279%，CI 分别为
  `[+3.370%, +81.392%]` 和 `[+3.370%, +128.401%]`。
- 相对 exact Continuum，ACCL mean/P95 point delta 为 -1.150%/-1.522%，95% CI
  均跨 0；throughput/goodput 提高 24.910%/29.536%，CI 分别为
  `[+1.041%, +83.493%]` 和 `[+9.764%, +51.561%]`。
- 当前结果支持 throughput 与 SLO-goodput 方向。mean/P95 JCT 只有有利 point
  estimate，区间证据仍不充分，完整四端点系统收益 claim 继续受限。
- 8/8 ACCL action 可审计，P1/P3 共 4 个 action 满足全部 exposure 条件；P2 没有
  qualifying action。5 个 low-value-live recompute event 产生 3841 computed tokens。
- exposure 与稳定 critical protection 分开解释：6/8 action 保护至少一个 critical
  candidate，6/8 也释放至少一个 critical candidate；4 个 qualifying action 中 2 个
  保护 critical，只有 1 个完全没有释放 critical。
- ACCL 相对 Continuum retained block-ms 降低 80.450%、mean TTFT 降低 7.326%，
  weighted TPOT 增加 4.782%、active/batch occupancy 增加 9.661%/10.565%，
  GPU-seconds/workflow 与能耗增加 3.625%/4.126%。完整 workflow 阶段时间保存在
  enriched summary。
- 所有资源预算通过：模型就绪后的 sampled service windows 总计 0.231834
  GPU-hour、0.066606 kWh；ACCL GPU-seconds/workflow 和 energy/workflow 为 fixed
  的 1.050385x/1.042820x；candidate compute amplification 为 0.413904，低于
  0.60。模型加载时间不进入这些 treatment service measurements。
- fixed 和 Continuum 各缺 1 个 failed request 的 token telemetry。baseline computed
  token 总量与 critical/off-critical split 只作描述，cross-arm token/amplification
  差异不作完整比较；workflow endpoint 不受该 coverage 缺口影响。

当前任务按以下顺序推进：

1. 使用 P4aa generic 与 enriched summary 形成论文 baseline 表和结果段，完整报告
   failure-inclusive point estimate、paired 95% CI、failure counts、mean/P95 JCT、
   throughput、SLO goodput、victim/reclaim、admission、serving telemetry 与 GPU cost。
2. 围绕 `selection -> release/retained block-ms/recompute -> scheduler service ->
   workflow endpoints` 解释系统效用转化，同时明确 exposure 已出现、critical
   protection 仍不一致。
3. v4/v5 仅保留为 lifecycle、ranking 和 action accounting 的组件证据，不继续寻找
   v4/v5 分歧，不修改 selector score。
4. computed-token 方向不设 gate；baseline token coverage 缺口只作描述。资源成本只
   按预注册 GPU-hours、能耗和 candidate compute-amplification 预算判断。
5. 当前阶段先完成 P4aa 论文证据整理，不自行扩张下一实验设计，不修改已完成
   manifest、raw artifact、SLO、capacity 或 workload，不开展对主线结论无帮助的测试。

当前执行 gate 为 `P4AA_PROSPECTIVE_MATRIX_COMPLETE`，claim gate 为
`SUPPORT_RATE_ENDPOINTS_HOLD_JCT_GAIN`。回答时先给出 throughput/goodput 的支持性
证据，再报告 mean/P95 CI 跨 0、critical protection 混合结果、baseline token coverage
边界和资源预算。保持直接陈述，按主线顺序执行，不询问非必要确认。
```

## 10. Key Local Artifacts

- `results/e1u/p4aa_prospective_matrix_v1_20260806.json`: frozen three-arm,
  three-order-block P4aa manifest, workload/exposure contract, and resource
  budgets; SHA256
  `c5ad20039335a6eb56df15e36b40cd05cf29937027492d508d0c6fa24ee5db02`.
- `results/e1u/p4aa_prospective_matrix_result_v1_20260806.json`: final nine-cell
  failure-inclusive pooled endpoints, paired 95% cluster intervals, favorable
  pair counts, failure accounting, victim/reclaim, admission, and observed token
  telemetry; SHA256
  `7a45fdf68087168d967dae57bb96869a9e90916c49d71ebee4d207fc180a0f2a`.
- `results/e1u/p4aa_prospective_enriched_result_v1_20260806.json`: critical and
  off-critical token coverage, retained block-ms, TTFT/TPOT, scheduler occupancy,
  GPU/energy cost, workflow-stage timing, resource-budget result, and prospective
  exposure/critical-protection audit; SHA256
  `e37fff50b4257da986a1e90311a8d07282512cafec7ba6696b2a1644651b722d`.
- `results/e1u_p4aa_prospective_v1_20260806/`: nine formal cell artifacts, GPU
  samples, and per-candidate-cell prospective exposure audits.
- `src/ml_ttl/p4aa_prospective_enriched_summary.py` and
  `tests/test_p4aa_prospective_enriched_summary.py`: enriched aggregation and
  focused contracts, including candidate-only compute-amplification gating and
  non-gating baseline token coverage; SHA256
  `c2128b4552b69a3e1db2b5e5824a5a1a8e758d1507cac5100a3d6a96bb44f18a`
  and `c36c777daa9dd1c36f69a0a56b2e9bc72cb44862c540b4cdd37fba3df420d834`.
- `results/e1u/p4z_three_arm_c768_paired_results_v4_repaired_20260806.json`:
  final repaired 18-cell pooled and matched-block-bootstrap result, five bounded
  terminal-missing adjudications, and 17+1 source ledger; SHA256
  `8163406028ff83b4bb02d9308bc4528c95733841aabd1ff5dde583ddbdbb5c3a`.
- `results/e1u/p4z_v4_offline_selection_oracle_20260806.json`: five eligible
  ACCL pressure episodes, 166 feasible subsets, runtime-oracle victim identity,
  and zero loss/regret/headroom; SHA256
  `d2260fba939e93ebd10d5af154248bf940c265d5e21fc9143d998bb4252f1637`.
- `src/ml_ttl/p4z_offline_selection_oracle.py` and
  `tests/test_p4z_offline_selection_oracle.py`: bounded hindsight analysis and
  two focused tests; SHA256
  `235857b5de7e6f4fd3caad653be5d184056d90946571dec7bcd72d30b1625d04`
  and `b650bacc055cb9b3cee0cb028672565ad46b3827120f0d7d295da07aaabe990a`.
- `results/e1u/p4z_ttft_development_manifest_d1_20260806.json`: two-cell
  ACCL-to-Continuum bounded-development manifest with the v4 workload, capacity,
  arrival, and SLO contracts; SHA256
  `d727cca666932df6d4ec25dff79bf0d400cb0095f66c99d31690f80ab73984b8`.
- `results/e1u/p4z_ttft_development_result_d1_retry1_20260806.json`: structured
  32/32 timing-coverage result, raw-status-preserving bounded adjudication,
  victim/recompute/JCT metrics, and node/task TTFT/decode/TPOT summaries; SHA256
  `b92c0c30a8e4977f8a71de4474e55efd808cbc9a4d28426055becd209922c7f6`.
- `src/ml_ttl/p4z_ttft_development_summary.py` and
  `tests/test_p4z_ttft_development_summary.py`: D1 summary generator and two
  focused tests; SHA256
  `3ca237b1922b27c2f3b6454760ff3558ec1ebeee19becb0864b5834cd2a3618e`
  and `ffc167f9580c15d1630bfb1399ed14bf468b77312315dcf647ed0adccb66b3b9`.
- `results/e1u_p4z_ttft_dev_d1_20260806/`: valid two-cell initial D1 attempt
  retained as an instrumentation-failure record because timing fields are null.
- `results/e1u_p4z_ttft_dev_d1_retry1_20260806/`: technical retry that removes
  only `--disable-log-stats` and supplies the raw 32/32 timing rows.
- `tools/p4z_run_ttft_development_d1_20260806.sh`: fresh-server two-cell D1
  launcher with timing stats enabled; SHA256
  `ce88e4b24946c4084bb9b9b9956dfb6a4418a639d98f7edcd0ed50f41303c71c`.
- `results/e1u/p4z_workflow_baseline_matrix_v4_adapter_diag_20260806.json`:
  current v4 manifest for the B2 fixed replacement; SHA256
  `1dfe3589de4da275771f94b278984367e53685f3834762a016846fbd5cf8a4fb`.
- `results/e1u/p4z_workflow_baseline_matrix_v4_20260806.json`: prior v4 manifest
  used by the other 17 cells; SHA256
  `347b69c7a56120e80b411affee09749751e1c5a272810294f0f41cc7ea2f8710`.
- `results/e1u_p4z_v4_adapter_diag_20260806/p4z_20260806_qwen3_8b_baseline_fixed_observe_c768_v4__B2/result.json`:
  clean B2 fixed replacement; SHA256
  `6e458b02660e2f348fb8e29bfbc874c65e7b3d1d6ee4a63a74d2eb86e2558fc5`.
- `results/e1u_p4z_v4_repaired_view_20260806/`: 18-link read-only aggregation
  view selecting 17 prior cells and the clean B2 fixed replacement.
- `src/ml_ttl/p4z_baseline_matrix_summary.py`: formal-cell discovery, bounded
  lineage adjudication, source ledger, pooled estimates, favorable pairs, and
  matched-block bootstrap output; SHA256
  `132857081631b3b41c20c31039bf1b988c600b420592da10ca5972799b4ed5bb`.
- `tests/test_p4z_baseline_matrix_summary.py`: focused matrix-summary contract
  tests; SHA256
  `765d3592b6ff65089bfb62bee519326009985a8b99edc313c953ed3cd3d5b7dc`.
- `docs/e1/E1J_WORKFLOW_AB_VALIDATION.md`: controlled 6.21% handoff result.
- `docs/e1/E1T_ONLINE_LOAD_CANARY_VALIDATION.md`: prospective load interaction.
- `docs/e1/E1U_LOAD_CALIBRATION_VALIDATION.md`: calibration HOLD and transition.
- `docs/e1/E1U1_LEASE_RESPONSE_PROTOCOL.md`: frozen unexecuted cap sweep.
- `docs/e1/REVISED_PAPER_MAINLINE_20260731.md`: preceding phase-aware mainline.
- `results/e1t/e1t_20260731_qwen3_8b_single_4090_open_loop_load_balanced_v2/`:
  E1t v2 result.
- `results/e1u/e1u0_20260731_qwen3_8b_single_4090_load_calibration_v1/`:
  E1u-0 v1 frozen result.
- `results/e1u/e1u0_20260731_qwen3_8b_single_4090_load_calibration_v2/`:
  completed load calibration and frozen load regimes.
- `results/e1u/p4b_20260801_qwen3_8b_single_4090_factorized_hindsight_v2/`:
  exact overload admission/action canary and historical HOLD result.
- `results/e1u/p4h_20260802_qwen3_8b_single_4090_fresh_three_load_v1/summary/result.json`:
  fresh three-load ACCL versus fixed and exact Continuum result; SHA256
  `7e514efe070d35e4b8a7e72b3cd2864d9e0a4eb8bd474d0c063303d949c0f360`.
- `results/e1u/p4i_20260802_qwen3_8b_single_4090_three_load_action_ablation_v1/summary/result.json`:
  action-versus-observe mechanism ablation; SHA256
  `3100c29b243f1042ca62e9e7fae6df4bcaf44be96096b5cfc2216e6055524818`.
- `results/e1u_v6_4_224cap_512blocks_fresh_canary_20260805/p4z_20260804_qwen3_8b_single_4090_odr_top1_observe_v6/protocol_conformance.json`:
  durable 224-cap v6.4 conformance PASS; SHA256
  `a39e38f2d3f780fdd2e1ed1c218567030dd17790abf3e7e56d479004dc113451`.
- `results/e1u_v6_4_224cap_512blocks_fresh_canary_20260805/p4z_20260804_qwen3_8b_single_4090_odr_top1_observe_v6/result.json`:
  fresh 512-block branch-only observe canary and lifecycle HOLD; SHA256
  `b58dc2a40617003bd77bf2756bf4b04cc76d0aa3438ab0574bf6130a3afe4481`.
- `results/e1u_v6_4_224cap_512blocks_fresh_canary_20260805/p4z_20260804_qwen3_8b_single_4090_odr_top1_observe_v6/scheduler_snapshot.json`:
  exact lease/admission timeline used for the lifecycle audit; SHA256
  `9a749b12159a1f37f0eb5adf6623ef226c91430961e3ada3a316512ea69b6854`.
- `data/e1u/p4z_odr_arrival_trace_v1.json`: explicit open-loop P4z arrival trace
  with both frozen workflows at `t=0` and stable arrival-index tie-break; SHA256
  `5f80b0ff1fbd14ed24a1179fd2b42ad25b4e19e184829965a2f5f20baf2710ca`.
- `src/ml_ttl/p4z_odr_topk_online_value.py`: P4z runner plus post-analysis v2
  victim diagnostic, D1 development manifest, and TTFT/TPOT request telemetry;
  current SHA256
  `af82b02656e266e2c7ea3a5f0aa886f7ea2468ea3544523d1ebfc03a13da8eef`.
  The formal matrix runner hash remains recorded inside the frozen manifest.
- `tests/test_p4z_odr_topk_online_value.py`: focused runner and victim-accounting
  contract tests; current SHA256
  `e76f173c6c23af660a153e1dad9dc04d46dc857bbf515beca0415ba7b7ab7ccf`.
- `/home/data/25_oyzx/Agentrix/vllm/vllm/entrypoints/openai/chat_completion/serving.py`:
  response passthrough for existing engine TTFT and first/last-token metrics;
  SHA256 `1c59d20e61b2f643b47ba6bee3bd48d8262cab0e3636044b9bae0ef047ba8e5e`.
- `/home/data/25_oyzx/Agentrix/vllm/tests/entrypoints/openai/chat_completion/test_serving_chat.py`:
  focused timing-payload preservation test; SHA256
  `8a8936a28aec2a20f56bb27f5fd649daf76d0f134e0e4590c9c21a88b222191e`.
- `src/ml_ttl/p4w_odr_accl_multiworkflow.py`: router propagation of top-level
  scheduler telemetry and request-error cleanup; SHA256
  `d28a0920c76336992a118818df96ff19d8b3c29ba034055a16c4b158995bb227`.
- `src/ml_ttl/p4z_workflow_metrics.py`: frozen P4z workflow metric and paired
  aggregation implementation; SHA256
  `3ed5cda4308b39d39422a7700ad4f183002421deac9a7e7d4d0a6a713765bd30`.
- `tests/test_p4z_workflow_metrics.py`: focused metric-contract tests; SHA256
  `f0185c0ae1f1abe6b17b5471ae01eb4b776d5d1d9de64a2dcdf157927ac301fd`.
- `/home/data/25_oyzx/cagent-work/offload/integrations/vllm_current_continuum.py`:
  dependency-aware Continuum adapter and scheduler telemetry; SHA256
  `a951ab86ff0412d0199a24fd5669672e8a1c6a25ea59a03654d13a53ebd4dbd9`.
- `/home/data/25_oyzx/cagent-work/offload/tests/test_current_continuum_adapter.py`:
  focused adapter lifecycle/telemetry tests; SHA256
  `427d25aba3b56dd1988287559ba459da16eed797d8d7403a886811cce0c6edcd`.
- `results/e1u/p4z_no_action_metric_calibration_c768_v2_20260806.json`:
  c768 no-action metric/SLO calibration; SHA256
  `b9556b338ad169f50597578ee37eb58749064f7223fc2fdf376ed0bc315c47c5`.
- `results/e1u/p4z_action_canary_gate_decision_c768_v2_20260806.json`:
  c768 natural/v5/v4 mechanism metrics and treatment-contrast gate; SHA256
  `7fc4377c6ec52bc36544f282e3d5b9f7e12cbb98ff484de30fb048fb01885599`.
- `results/e1u/p4z_20260806_qwen3_8b_single_4090_odr_natural_observe_c768_v2/result.json`:
  valid c768 no-action canary; SHA256
  `972bde5615089f7bac785040a9e2264205b14ff2ceb189f106f55997172ed14f`.
- `results/e1u/p4z_20260806_qwen3_8b_single_4090_odr_v5_action_c768_v2/result.json`:
  valid c768 v5 action canary; SHA256
  `57f7dff90834fe83fff01f0d6f9b75d0ba4e77f4aad16bbdc972adbd5a63f96a`.
- `results/e1u/p4z_20260806_qwen3_8b_single_4090_odr_v4_action_c768_v2/result.json`:
  valid c768 v4 action canary; SHA256
  `55aad6c7fedc0f07028a8f8bc3b316fe495d49ae428008aca700c3d412c870f7`.
