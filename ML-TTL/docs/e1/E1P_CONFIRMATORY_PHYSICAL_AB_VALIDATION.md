# E1p Confirmatory Physical A/B Validation

## Preregistered outcome

Run `e1p_20260730_qwen3_8b_single_4090_confirmatory_physical_ab_v1`
completed all 120 trials and returned
`NO_PHYSICAL_GAIN_IN_FROZEN_POPULATION`.

All 15 integrity checks passed: the run covered twenty canary-excluded workflows,
balanced forty trials per arm, reproduced tool outputs and continuation branches,
used frozen actions and reversed orders, maintained bounded registration, released
all arrival claims, issued no unselected claim, recorded zero forced eviction,
disabled CPU offload, and cleared final protections.

## Primary comparison

| Metric | Per-tool | Gated conditional | Difference |
| --- | ---: | ---: | ---: |
| Mean workflow JCT | 783.609 ms | 787.294 ms | -3.684 ms gain |
| p95 workflow JCT | 993.885 ms | 999.798 ms | +5.913 ms |
| Computed continuation tokens | 56,528 | 58,560 | +2,032 |
| Cached continuation tokens | 14,064 | 12,032 | -2,032 |

The paired median gain was +0.395 ms and gated won 23 of 40 paired units. The
mean relative gain was -0.5266%, with workflow-cluster 90% CI
[-1.6722%, +0.5207%]. Positive mean JCT, positive lower bound, and token
noninferiority failed; the p95 guardrail passed.

## Secondary comparison

Gated conditional improved mean JCT by 4.189 ms and reduced computed tokens by
2,000 relative to raw conditional. Its 90% relative-gain interval
[-0.5683%, +1.2580%] crossed zero, so the secondary latency signal remains
inconclusive.

## Negative-control diagnostic

The frozen gate intentionally creates same-action controls:

- In fallback workflows, gated and per-tool actions are identical. Their paired
  JCT difference had mean -0.361 ms, standard deviation 31.664 ms, and range
  [-87.675, +85.483] ms.
- In retain workflows, gated and raw-conditional actions are identical. Their
  paired JCT difference had mean +3.938 ms, standard deviation 17.630 ms, and
  range [-2.576, +86.340] ms.

The token traces show that identical 20 ms actions sometimes retained 1,056
tokens in one arm and only 48 in another. The current runner waits for all three
prefix loads before starting any tool. With `max_num_seqs=1`, earlier Agent leases
age while later Agent prefixes load, placing 10-40 ms TTLs close to a discontinuous
expiry boundary. Small scheduling variation can therefore flip a full continuation
between reuse and recomputation.

## Interpretation and next correction

The preregistered result rejects a physical gain claim for this exact controlled
runner and population. The same-action diagnostic also shows that the runner's
handoff timing is too variable for a clean estimate of the smaller conditional
policy increment.

Before another powered A/B, the physical workflow should start each local tool as
soon as that Agent's initial model turn completes, matching the TTL label's
decision-to-next-continuation interval. A bounded canary should then require
same-action token identity or a preregistered low variance threshold. Only after
that gate passes should the twenty-workflow comparison be repeated.
