# P4aa/P4ab Paper-Facing Results

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Stage: evidence synthesis for manuscript drafting
- Origin Date: 2026-08-09
- Version Label: p4aa_p4ab_p4ad_paper_results_v2
- Verification Status: ANALYZED
- Evidence Boundary: P4aa/P4ab system matrices and the bounded P4ad E2/E3/E4
  victim-identity diagnosis
- Claim Boundary: comparisons use an internal hard-retention control and local,
  paper-derived Continuum reproductions; no author implementation was available

## Baseline identity

Use the following names consistently in the manuscript:

| Short label | Paper-facing definition |
|---|---|
| Fixed | Internal hard-retention control with no policy-selected admission victim release |
| Continuum-topology | Local paper-derived Continuum scheduling/soft-retention reproduction using frozen topology TTLs |
| Continuum-adaptive | Local paper-derived Continuum scheduling/soft-retention reproduction using request-level adaptive TTLs calibrated before the measured matrix |

P4aa compares ACCL with Fixed and Continuum-topology. P4ab compares ACCL with
Fixed, Continuum-adaptive, and a criticality-blind development arm. Claims must
not imply access to the Continuum authors' implementation.

## P4aa: current supportive system result

P4aa contains three matched order blocks and nine fresh-server cells. All nine
ACCL workflows completed; Fixed and Continuum-topology each completed eight of
nine. Both baseline failures remain in failure-inclusive endpoints. They share
the same supervisor-side `ConductResearch` fanout contract violation, so the
failure difference cannot be attributed solely to cache treatment.

| Metric | ACCL | Fixed | Continuum-topology |
|---|---:|---:|---:|
| Completed / submitted workflows | 9 / 9 | 8 / 9 | 8 / 9 |
| Mean JCT (s) | 69.095 | 69.536 | 69.899 |
| P95 JCT (s) | 82.924 | 86.943 | 84.205 |
| Throughput (workflow/s) | 0.032433 | 0.025500 | 0.025965 |
| 75 s SLO goodput (workflow/s) | 0.025226 | 0.015938 | 0.019474 |
| Actual victims | 18 | 0 | 46 |
| Reclaimed blocks | 811 | 0 | 2439 |
| Admission-wait P95 (ms) | 2303.180 | 3851.119 | 2898.078 |

Relative to Fixed, ACCL improves throughput by 27.19% (paired 95% CI
3.37% to 81.39%) and SLO goodput by 58.28% (3.37% to 128.40%). Relative to
Continuum-topology, the corresponding improvements are 24.91% (1.04% to
83.49%) and 29.54% (9.76% to 51.56%). All three matched blocks favor ACCL on
both rate endpoints.

Mean and P95 JCT point estimates favor ACCL. Relative to Fixed they change by
-0.64% (95% CI -3.58% to 1.86%) and -4.62% (-21.05% to 2.39%). Relative to
Continuum-topology they change by -1.15% (-6.63% to 10.63%) and -1.52%
(-6.31% to 7.04%). These intervals leave the latency effect unresolved at the
current three-block sample size.

Serving diagnostics show the conversion path behind the rate result. Relative
to Continuum-topology, ACCL reduces mean TTFT by 7.33% and retained block-ms by
80.45%, while active-sequence occupancy rises 9.66%. Weighted TPOT rises 4.78%,
GPU-seconds/workflow rises 3.63%, and energy/workflow rises 4.13%. Every
preregistered resource budget passes. Fixed and Continuum-topology each lack
token telemetry for one failed request, so their cross-arm token totals remain
descriptive and do not affect workflow endpoint accounting.

### Manuscript-ready result paragraph

On the frozen P4aa real-GPU workload, ACCL completed 9/9 workflows, compared
with 8/9 for each local baseline. Failure-inclusive throughput increased by
27.2% over the internal fixed-retention control and by 24.9% over our
paper-derived Continuum-topology reproduction; 75 s SLO goodput increased by
58.3% and 29.5%, respectively. Paired cluster-bootstrap intervals excluded zero
for both rate endpoints. Mean and P95 JCT point estimates were favorable, with
changes of -0.6%/-4.6% versus Fixed and -1.2%/-1.5% versus
Continuum-topology, while their intervals crossed zero. ACCL reduced mean TTFT
and retained block-ms relative to Continuum-topology and increased concurrent
service occupancy, at a measured 3.6% GPU-seconds/workflow cost that remained
within the preregistered budget. The two baseline failures had the same
supervisor fanout contract violation, which limits attribution of the full rate
gain to cache policy alone.

## P4ab c512: stronger-baseline replication and diagnosis

P4ab contains four matched order blocks, 16 fresh-server cells, and 12/12
completed workflows per arm. Token, request timing, scheduler, GPU, stage, and
victim telemetry are complete for all 16 cells.

| Metric | ACCL aware | Criticality-blind dev arm | Fixed | Continuum-adaptive |
|---|---:|---:|---:|---:|
| Mean JCT (s) | 61.378 | 60.511 | 60.759 | 60.078 |
| P95 JCT (s) | 72.243 | 67.685 | 77.228 | 70.154 |
| Throughput (workflow/s) | 0.032996 | 0.034092 | 0.033534 | 0.033133 |
| 75 s SLO goodput (workflow/s) | 0.032996 | 0.034092 | 0.027945 | 0.033133 |
| Actual victims | 18 | 22 | 0 | 8 |
| Reclaimed blocks | 974 | 1200 | 0 | 527 |
| Admission-wait P95 (ms) | 2351.376 | 3214.714 | 2408.494 | 2903.078 |
| All computed prompt tokens | 121552 | 124077 | 111597 | 128040 |
| Compute amplification | 0.4214 | 0.4290 | 0.3888 | 0.4400 |

Relative to Continuum-adaptive, ACCL's mean JCT, P95 JCT, and rate endpoints
change by +2.16%, +2.98%, and -0.41%; all endpoint intervals cross zero. ACCL
reduces mean TTFT by 14.30%, all computed prompt tokens by 5.07%, and
eviction-conditioned recomputation tokens by 54.09%, while weighted TPOT rises
4.91%. This result shows a mechanism-level compute and TTFT difference without
a repeatable end-to-end advantage over the stronger adaptive baseline.

Relative to Fixed, ACCL changes mean JCT by +1.02%, P95 JCT by -6.45%,
throughput by -1.60%, and SLO goodput by +18.08%; every endpoint interval crosses
zero. Fixed has two workflows above the 75 s SLO, which creates the goodput
point-estimate difference despite equal completion counts.

The current criticality-blind development arm cannot identify the causal value
of criticality-aware victim choice. Its formal v1.1 runs produced no victim
identity contrast, while the later v1.3 canary produced identity contrast by
allowing 48--51 additional reclaimed blocks. The latter mixes identity and
release capacity. P4ab therefore provides a stronger baseline stress test and a
mechanism diagnosis; it does not yet provide the paper's criticality-treatment
contrast.

## P4ad: capacity-matched victim-identity diagnosis

P4ad followed P4ab with a two-block capacity-matching contract. E2 is the only
exposure-qualified block: all three comparator actions selected a different
victim tuple from the aware shadow while keeping victim count, admission flip,
and released capacity within two KV blocks. The selected tuple had greater
critical-path loss weight in all three actions. E2's descriptive point estimates
favor aware by 0.45%/4.58% on mean/P95 JCT and 2.26% on throughput/SLO goodput.

E3 at c480 and reverse-order E4 at c512 completed successfully but found no
alternative tuple inside the frozen matching contract, so no victim-identity
treatment was applied. Both no-exposure blocks produced endpoint differences
larger than E2. They show that independent serving trajectories can create
large point-estimate variation without a criticality treatment. P4ad therefore
supports the component claim that online criticality can change a
capacity-matched victim tuple. It does not yet identify a stable causal effect
on critical-path recomputation or workflow endpoints. The complete diagnosis is
recorded in `docs/e1/P4AD_CAPACITY_MATCHED_DIAGNOSIS_20260809.md`.

## Current claim hierarchy

1. P4aa supports a workload-specific throughput and SLO-goodput gain relative
   to the disclosed local baselines.
2. P4aa mean/P95 JCT point estimates are favorable; their uncertainty intervals
   leave the latency-gain claim open.
3. P4ab c512 shows that the rate advantage does not repeat against the adaptive
   reproduction under the current branching workload.
4. P4ad E2 demonstrates an online criticality-driven victim-identity contrast
   under matched instantaneous admission utility.
5. P4ad E2 endpoint estimates are favorable but remain descriptive; E3/E4 no-
   exposure blocks show that a stable criticality-attributed endpoint gain has
   not yet been established.

Computed-token direction is descriptive. GPU-hours, energy, and compute
amplification remain the resource-cost gates.

## Sources

- `results/e1u/p4aa_prospective_matrix_result_v1_20260806.json`
- `results/e1u/p4aa_prospective_enriched_result_v1_20260806.json`
- `results/e1u/p4ab_branching_pressure_established_enriched_result_v1_2_20260809.json`
- `results/e1u/p4ad_capacity_matched_canary_c512_e2_result_v1_20260809.json`
- `results/e1u/p4ad_capacity_matched_canary_c480_e3_result_v1_20260809.json`
- `results/e1u/p4ad_capacity_matched_canary_c512_e4_result_v1_20260809.json`
- `docs/e1/P4AA_BASELINE_PROVENANCE_20260807.md`
- `docs/e1/P4AD_CAPACITY_MATCHED_DIAGNOSIS_20260809.md`
