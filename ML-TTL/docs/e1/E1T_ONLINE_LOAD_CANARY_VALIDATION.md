# E1t Prospective Open-Loop Load Canary Validation

## Decision summary

E1t v2 completed 64 sessions and 960 physical workflow executions on one RTX
4090. All twelve integrity checks passed. The frozen primary decision is
`NO_PROSPECTIVE_CONTEXTUAL_TTL_SIGNAL` because raw contextual TTL improved
high-load throughput by 0.932%, below the preregistered 1% threshold. Its
computed-token and p95 JCT guardrails both passed.

The result contains a small prospective contextual-TTL signal, but its magnitude
does not satisfy the promotion rule. It provides stronger evidence that TTL value
depends on online load and weaker evidence that the current contextual policy is
ready for promotion.

## Frozen execution

- Model and device: Qwen3-8B on one RTX 4090.
- Cache geometry: 256 GPU KV blocks, `max_num_seqs=4`, no CPU offload.
- Population: 15 new physical workflows selected from E1n policy-conflict
  strata; all E1p and E1s physical workflows were excluded.
- Arms: unprotected native LRU, per-tool value TTL, raw contextual TTL, and
  gated contextual TTL.
- V2 balance: eight repeats per load; every arm occupied every execution
  position twice.
- Load inputs: 300 ms and 150 ms open-loop interarrival intervals.
- Tool variation: real local search operations; no synthetic pressure.

V1 used three repeats and passed the canary gate with a 1.527% high-load raw
contextual gain. Since four arms could not occupy all four order positions in
three repeats, v2 supersedes v1 for the primary interpretation. V1 remains a
frozen canary artifact and is not pooled with v2.

## V2 aggregate results

| Load | Comparison | Throughput | Mean JCT gain | p95 JCT change | Computed tokens |
|---|---|---:|---:|---:|---:|
| Moderate | Raw contextual vs per-tool | -0.420% | -29.813 ms | -1.605% | +3,104 |
| Moderate | Gated contextual vs per-tool | -0.412% | +25.520 ms | -0.383% | +1,792 |
| Moderate | Per-tool vs unprotected | +2.524% | +155.824 ms | n/a | -23,264 |
| High | Raw contextual vs per-tool | +0.932% | +58.088 ms | -1.744% | -2,128 |
| High | Gated contextual vs per-tool | +0.757% | +61.200 ms | -1.606% | -2,368 |
| High | Per-tool vs unprotected | -0.564% | -83.192 ms | n/a | -5,968 |

Positive mean JCT gain means lower JCT for the candidate. The raw contextual
load interaction was +1.352 percentage points: its advantage over per-tool TTL
increased from -0.420% at the 300 ms interval to +0.932% at the 150 ms interval.

## Repeat-level exploratory analysis

The following paired analysis was specified after observing the frozen aggregate
decision. It is descriptive and cannot replace the preregistered gate. Each
repeat pairs candidate and baseline sessions at the same load and workflow set.
The interval is a two-sided 90% Student t interval over eight paired throughput
percentage gains.

| Load | Comparison | Mean paired gain | 90% interval | Positive repeats |
|---|---|---:|---:|---:|
| Moderate | Raw contextual vs per-tool | -0.409% | [-1.786%, +0.968%] | 4/8 |
| Moderate | Gated contextual vs per-tool | -0.389% | [-1.684%, +0.905%] | 2/8 |
| Moderate | Per-tool vs unprotected | +2.534% | [+1.122%, +3.945%] | 8/8 |
| High | Raw contextual vs per-tool | +0.930% | [+0.027%, +1.833%] | 6/8 |
| High | Gated contextual vs per-tool | +0.759% | [-0.046%, +1.564%] | 6/8 |
| High | Per-tool vs unprotected | -0.561% | [-0.982%, -0.140%] | 1/8 |

This analysis supports three observations:

1. Raw contextual TTL has a repeatable small positive effect at the high input
   rate, while the effect size remains below the frozen 1% promotion target.
2. Per-tool TTL has a stable positive effect at the 300 ms input interval and a
   stable negative throughput effect at the 150 ms interval.
3. The existing harm gate reduces the high-load raw gain and does not provide a
   stable moderate-load advantage. Its offline risk score is therefore missing
   an important online-load variable.

## Mechanism interpretation

Both configured load levels exceeded realized service throughput. Offered load
was 3.33 and 6.67 workflows/s, while realized throughput stayed near 2.05 to
2.10 workflows/s. Maximum overlap reached 10-13 in the moderate cell and 14-15
in the high cell. Therefore E1t identifies two degrees of saturation, not a
sub-saturation-to-overload response curve.

The policy ranking changes across these saturation levels. Per-tool protection
saves 23,264 computed continuation tokens and improves throughput by 2.524% in
the less saturated cell. Under heavier saturation, it still saves 5,968 tokens
yet reduces throughput by 0.564% and increases mean JCT by 83.192 ms. Raw
contextual TTL then recovers 0.932% throughput relative to per-tool and saves an
additional 2,128 computed tokens.

Computed-token savings alone therefore do not determine workflow completion
time. Retained blocks also consume scarce GPU cache capacity, alter eviction and
queue interactions, and can delay work that has higher immediate value. This is
direct experimental support for including online GPU pressure in the TTL
decision.

## Evidence strength for the research line

The evidence is moderate for the narrower mechanism claim that
continuation-cache retention value changes with online load. The sign reversal
is balanced across order positions, uses new physical workflows, and passes all
runtime-integrity checks. Both configured levels were already saturated, the
fixed 1000 ms arrival claim expired before admission for many protected blocks,
and workflow-level gains were concentrated. These limitations prevent a strong
load-response claim.

The evidence is moderate for a load-aware contextual controller: E1t shows room
for choosing different retention behavior at different pressure levels, but no
load-conditioned policy was trained or prospectively evaluated here.

The evidence is limited for stable superiority of the current ML TTL over the
per-tool baseline. The primary threshold failed, moderate-load contextual gains
were negative, and the sample is enriched for policy disagreement rather than
drawn to estimate natural workload prevalence.

The post-run pipeline audit in `E1_PIPELINE_ROOT_CAUSE_AUDIT.md` supersedes the
earlier stronger wording. It separates the current contextual-policy result from
the independently positive arrival-to-admission lease-handoff result.

## E1u next experiment

E1u should test pressure-aware TTL arbitration in two stages.

### Stage 1: load calibration

Run short baseline-only sessions at approximately 1.2, 1.8, 2.2, and 3.3
offered workflows/s, corresponding to interarrival intervals near 833, 556, 455,
and 300 ms. Measure realized overlap, queue wait, throughput, and GPU KV
occupancy. Freeze three regimes after calibration: sub-saturation, knee, and
overload. Calibration outcomes select load points only and must not tune TTL
actions.

### Stage 2: prospective arbitration test

Develop a pressure-aware controller on separate development workflows. The
minimum viable controller selects or interpolates among unprotected LRU,
per-tool TTL, and contextual TTL using pre-decision signals such as active KV
blocks, reclaimable blocks, queue depth, running sequences, and the contextual
reuse-value estimate. Compare it against each fixed arm across the three frozen
load regimes.

Use fresh workflows for confirmation because E1t outcomes are now observed.
Primary success should require workload-weighted workflow completion time or
throughput improvement, p95 JCT non-inferiority, and computed-token
non-inferiority. Also report the load-by-policy interaction and the fraction of
decisions assigned to each fallback arm.

E1u should first establish an oracle upper bound from development data. If the
best pressure-conditioned arm improves the strongest fixed arm by less than 1%,
further ML training has little practical headroom on this hardware and workload.

## Reproducibility

- V2 result: `results/e1t/e1t_20260731_qwen3_8b_single_4090_open_loop_load_balanced_v2/summary/result.json`
- V2 decision: `results/e1t/e1t_20260731_qwen3_8b_single_4090_open_loop_load_balanced_v2/summary/decision.json`
- V2 sessions: `results/e1t/e1t_20260731_qwen3_8b_single_4090_open_loop_load_balanced_v2/raw/sessions.jsonl`
- Frozen config: `experiments/e1t/configs/prospective_open_loop_load_canary_single_4090_v2.json`
- Full unit suite: 218 tests passed.
