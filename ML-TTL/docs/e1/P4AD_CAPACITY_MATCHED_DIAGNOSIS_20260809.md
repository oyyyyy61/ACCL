# P4ad Capacity-Matched Victim-Identity Diagnosis

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Stage: post-experiment mechanism and endpoint diagnosis
- Origin Date: 2026-08-09
- Version Label: p4ad_capacity_matched_diagnosis_v1
- Verification Status: ANALYZED
- Input Coverage: E2, E3, and E4; six valid GPU cells; 18/18 completed
  workflows; 342/342 request rows with complete telemetry
- Claim Boundary: bounded development evidence; each block contains one cell per
  arm and has no confidence interval or paper-level endpoint authorization

## Research question

The P4ad diagnostic asks whether frozen online workflow criticality changes the
victim tuple after matching immediate admission utility. The matching contract
holds victim count and admission flip fixed and permits at most two KV blocks of
release-capacity difference. This diagnostic isolates victim identity at the
action where an alternative exists. It does not impose a computed-token
direction and does not replace the failure-inclusive system endpoints.

## Executed blocks

| Block | Capacity | Arm order | Identity treatment | Mean JCT delta | P95 JCT delta | Throughput delta | SLO-goodput delta |
|---|---:|---|---|---:|---:|---:|---:|
| E2 | 512 | aware, matched | yes, 3/3 actions | -0.445% | -4.580% | +2.262% | +2.262% |
| E3 | 480 | aware, matched | no, 0/3 actions | -4.524% | -8.676% | +7.230% | +60.845% |
| E4 | 512 | matched, aware | no, 0/2 actions | -15.809% | -23.063% | +22.819% | +84.228% |

The deltas use ACCL-aware relative to the capacity-matched comparator; negative
JCT and positive rate deltas favor aware. Every cell submitted and completed
three workflows with no failures. E3 and E4 each had one comparator workflow
above the 75 s SLO, rather than a failed workflow.

## Treatment and mechanism evidence

E2 is the only exposure-qualified block. Its three comparator actions all had a
forced alternative, victim-identity contrast, and critical-tuple contrast. The
selected-versus-aware-shadow release differences were +1, -2, and 0 KV blocks,
with the same two-victim count and the same admission flip. The comparator
selected tuple had greater critical-path loss weight in all three actions:
275.231 versus 273.715, 113.543 versus 74.800, and 99.004 versus 54.656. This is
direct component evidence that the frozen criticality signal changes victim
identity while preserving instantaneous admission utility.

The realized cross-run trajectories remain different. Aware took two release
actions, evicted four leases, and reclaimed 216 blocks; the comparator took
three actions, evicted six leases, and reclaimed 325 blocks. Aware's realized
victims contained one fan-in/backbone lease, one winner lease, and two
off-critical leases. The comparator contained one fan-in/backbone lease and
five off-critical leases. Eviction-conditioned recomputation was 2,006 tokens
for aware, all classified as critical, and 2,119 for the comparator, split into
1,149 critical and 970 off-critical tokens. The observed trajectory therefore
does not establish the full protection chain from victim selection to reduced
critical-path recomputation.

E3 and E4 encountered real pressure and valid release actions, but no matched
alternative victim tuple was available. The comparator consequently used the
aware-shadow tuple for every treatment opportunity. Their larger endpoint
differences occurred without victim-identity exposure and quantify run,
generation, batching, and trajectory variation. E4 reverses arm order, so one
fixed order effect alone does not account for the observed variation.

## Endpoint interpretation

E2 supplies a favorable development signal: mean/P95 JCT improved by
0.45%/4.58%, throughput and SLO goodput improved by 2.26%, admission-wait P95
fell by 22.75%, and GPU-equivalent seconds per workflow fell by 4.23%. Weighted
TPOT increased by 5.59%. With one block and three workflows per arm, these are
descriptive point estimates. Different realized action counts and release
amounts prevent attributing the full endpoint difference to victim identity.

E3 and E4 cannot support a criticality-attribution claim. In both blocks, the
comparator applied no identity treatment while producing endpoint differences
larger than E2. Pooling the three blocks would also mix c480 and c512 pressure.
The correct paper-facing result is therefore a component-level selector
contrast from E2, alongside an explicit statement that a stable end-to-end
criticality effect remains unresolved.

## Resource accounting

Across all six cells, observed use was 563.663 GPU-equivalent seconds
(0.1566 GPU-hours) and 0.04918 kWh. The maximum cell compute amplification was
0.4044, below the 0.60 budget. All block-level GPU-hour, energy, and compute
budgets passed. The aggregate aware-versus-comparator resource difference is
descriptive because E3 and E4 had no treatment and E3 used a different pressure
level.

## Statistical fallacy scan

| Risk | Assessment |
|---|---|
| Simpson's paradox | No cross-pressure pooling is used; c480 and c512 remain separate. |
| Ecological fallacy | Action-level treatment evidence is not promoted to workflow-level causal benefit. |
| Berkson's paradox | The workload deliberately enriches pressure exposure, limiting population generalization. |
| Collider bias | No post-treatment variable is used to adjust endpoint comparisons. |
| Base-rate neglect | Submitted, completed, SLO-good, action, and request denominators are reported explicitly. |
| Regression to the mean | Blocks were not selected from a prior extreme endpoint; the repeated blocks still reveal high run variance. |
| Survivorship bias | Failure-inclusive endpoints include every submitted workflow; all 18 completed here. |
| Look-elsewhere effect | All preregistered endpoint directions, including TPOT degradation, are reported. |
| Forking paths | E2/E3/E4 remain labeled development blocks; no post-hoc endpoint promotion is allowed. |
| Correlation versus causation | Only E2's within-action tuple contrast supports a treatment claim; cross-run endpoints remain descriptive. |
| Reverse causality | No evidence that future workflow outcome was used by the online selector; realized trajectories can still affect later opportunity sets. |

## Decision for the paper mainline

1. Keep P4aa as the current paper-facing system result for failure-inclusive
   JCT, throughput, and SLO goodput against the disclosed local baselines.
2. Use P4ad E2 as a component canary showing that online criticality can change
   victim identity under matched immediate admission utility.
3. Do not claim that P4ad has already demonstrated stable critical-path KV
   protection or a causal endpoint gain. The realized critical recomputation
   composition and the no-exposure variance blocks leave that chain open.
4. Freeze the v5 ranking and the capacity-matching contract. Relaxing the
   two-block tolerance would mix victim identity with release capacity and
   repeat the P4ab v1.3 confound.
5. Stop repeating this same two-arm geometry. A subsequent GPU block is useful
   only when its frozen workload prospectively provides multiple
   capacity-matched victim tuples; otherwise it adds another no-exposure run
   without resolving the paper question.

## Artifact ledger

| Artifact | SHA-256 |
|---|---|
| `p4ad_capacity_matched_canary_manifest_c512_e2_v1_20260809.json` | `8cc0acd3aac452d07280c2d8bfcb0828c373e332a7a392c313f8a1dbd3b1a455` |
| `p4ad_capacity_matched_canary_c512_e2_result_v1_20260809.json` | `2d6d205309e446677b4ba88964492352842ab2d5023b753f01503c67c376e1d6` |
| `p4ad_capacity_matched_canary_manifest_c480_e3_v1_20260809.json` | `34d4a88818812780e56f7545f3bbff4f192cab97828904fff6996e1780cc2676` |
| `p4ad_capacity_matched_canary_c480_e3_result_v1_20260809.json` | `9770bfb6ae8bd5b3b053217515d7c9f94340e896a5b636d2433cdfd7bea65823` |
| `p4ad_capacity_matched_canary_manifest_c512_e4_v1_20260809.json` | `de36a85b617d1c88c63902d374f054c0ee84ca39b16817c91d110e39cfb7310e` |
| `p4ad_capacity_matched_canary_c512_e4_result_v1_20260809.json` | `4364ccf180b407d0af20bf1ad7b58cb0b34b4fa2740f43f4a0d18a3d70c22169` |
