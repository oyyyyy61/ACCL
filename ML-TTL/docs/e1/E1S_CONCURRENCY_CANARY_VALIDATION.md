# E1s Real-Workflow Concurrency Canary Validation

## Runs

- V1 run: `e1s_20260730_qwen3_8b_single_4090_real_workflow_concurrency_v1`.
- V2 run: `e1s_20260730_qwen3_8b_single_4090_real_workflow_concurrency_v2`.
- Each run completed 27 sessions and 162 workflow executions over the same six
  frozen diagnostic workflows.
- All sessions realized their requested workflow concurrency, reproduced the
  real local tools, used immediate load-to-tool handoff, and ended with zero
  active TTL protections.

## V1 accounting hold

V1 returned `HOLD_RUNTIME_INTEGRITY` because it required every block protected
by an arrival claim to be released at request admission. Under scheduler
contention, a claim may reach its frozen 1000 ms deadline before admission.
Normal TTL expiry then removes the protection, so admission cannot release it a
second time. V1 claimed 6113 blocks, released 5603 at admission, and leaked no
protections.

V2 replaced that invalid equality with bounded accounting,
`0 <= released <= claimed`, while retaining the zero-final-protection check.
No workload, policy, cache, repeat, or performance setting changed. V2 claimed
5741 blocks, released 5071 at admission, and passed every integrity check.

## V2 primary result

V2 returned `CONCURRENCY_AMPLIFICATION_SIGNAL`.

| Concurrency | Policy vs per-tool | Throughput gain | Mean JCT gain | Computed-token difference | p95 JCT change |
|---:|---|---:|---:|---:|---:|
| 1 | gated conditional | +0.371% | +1.259 ms | 0 | +0.088% |
| 2 | gated conditional | +5.501% | +54.185 ms | -4880 | -0.357% |
| 4 | gated conditional | +4.646% | +17.760 ms | -3840 | -3.583% |
| 1 | raw conditional | -0.291% | -0.989 ms | 0 | -0.137% |
| 2 | raw conditional | +8.699% | +78.091 ms | -7648 | +1.091% |
| 4 | raw conditional | +4.705% | +87.942 ms | -3952 | -1.116% |

The frozen primary interaction was +4.275 percentage points: gated throughput
gain at concurrency four minus its gain at concurrency one. All four signal
checks passed.

## Two-run stability analysis

V1 performance remains usable as descriptive replication evidence because its
hold concerned an invalid accounting assertion and every request completed
without a protection leak. Pooling the six paired repeats from V1 and V2 gives:

| Concurrency | Gated throughput gain | Positive gated repeats | Raw throughput gain | Positive raw repeats |
|---:|---:|---:|---:|---:|
| 1 | +0.36% | 4/6 | -0.13% | 3/6 |
| 2 | +6.00% | 6/6 | +7.52% | 6/6 |
| 4 | +2.44% | 4/6 | +6.15% | 6/6 |

Across the two runs, gated and raw conditional TTL reduced computed
continuation tokens at concurrency two by 9776 and 13408 tokens respectively.
At concurrency four the corresponding reductions were 4832 and 10688 tokens.

The concurrency-two effect is the cleanest gated result. The gated
concurrency-four estimate is unstable: its six paired throughput effects range
from -3.86% to +6.31%. Raw conditional TTL is positive in all six
concurrency-four repeats, ranging from +0.36% to +10.82%.

## Interpretation

Real overlap creates a measurable TTL opportunity that is absent in serial
execution. Under concurrency, retained continuation prefixes displace enough
recomputation to improve both completed workflows per second and mean workflow
completion time. This result directly supports studying continuation-cache
retention under online multi-workflow load.

The current offline harm gate suppresses part of that opportunity. At
concurrency four, raw conditional TTL improved mean JCT for all six diagnostic
workflows in the pooled analysis, including workflows assigned to fallback by
the gate. The gate was trained around isolated policy harm and has no live
queue or cache-pressure context, so its decisions need not preserve their
ranking after concurrent workflows change eviction and admission dynamics.

E1s does not establish a population-level benefit. Its six workflows were
selected for mechanism diagnosis, sessions used closed waves, and the same
workflow population appears in both runs. The result supports a fresh
validation stage and does not justify changing vLLM's global shared-prefix
management.

## Next experiment

Run an E1t prospective load-validation experiment with workflows excluded from
E1q-E1s and an open-loop arrival process. Freeze two offered-load levels around
the observed useful region, retain per-tool, raw conditional, and gated
conditional arms, and treat offered arrival rate as part of the experimental
condition. Primary metrics are steady-state goodput and workflow JCT; p95 JCT,
computed continuation tokens, overload rate, queue wait, claim expiry, and
cache occupancy are guardrails and mechanism metrics.

E1t should first test whether the conditional TTL effect transfers to fresh
workflows and realistic arrivals. A load-aware gate can then be developed on a
separate development split only if the raw-versus-gated gap reproduces. This
ordering prevents the six diagnostic workflows from defining the next policy.
