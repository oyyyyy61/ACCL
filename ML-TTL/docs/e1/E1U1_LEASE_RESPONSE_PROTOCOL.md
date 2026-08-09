# E1u-1 Lease-Response Gate

## Purpose

Test whether the post-arrival lease duration has physically exploitable headroom
before developing another learned TTL policy. E1u-1 is a development oracle
gate. It cannot support a production or general-workload claim.

## Frozen inputs

- Qwen3-8B on one RTX 4090, 256 GPU KV blocks, `max_num_seqs=4`, and no CPU
  offload.
- The 15 E1u development workflows and their real local-search operations.
- The sub-saturation, knee, and overload rates selected by a completed E1u-0
  calibration. Expected rates from the current grid are 1.0, 2.5, and 3.8
  workflows/s; the result file is authoritative.
- Identical per-tool value TTL actions in every arm.
- Immediate per-Agent tool handoff and open-loop workflow arrivals.

## Intervention

Vary only the arrival-to-admission claim cap:

| Arm | Claim cap |
|---|---:|
| `claim_0` | disabled |
| `claim_50` | 50 ms |
| `claim_100` | 100 ms |
| `claim_250` | 250 ms |
| `claim_500` | 500 ms |
| `claim_1000` | 1000 ms |

Use two balanced repeats at each calibrated load. Rotate arm and workflow order.
This yields 36 physical sessions and 1,080 workflow executions.

## Estimands

Primary: mean workflow completion time, computed separately by load and as an
equal-load weighted aggregate.

Guardrails:

- completed workflows/s;
- p95 workflow completion time;
- computed continuation tokens;
- claimed, released, expired, and forced-evicted blocks;
- continuation queue wait and claim block-ms.

The strongest endpoint (`claim_0` or `claim_1000`) is the fixed-policy
comparator. The development oracle may select one intermediate cap per load.

## Go/no-go gate

Advance passive pressure-adaptive leasing only when the load-aware duration
oracle satisfies all of the following:

- at least 2% equal-load weighted mean-JCT improvement over the strongest
  endpoint;
- no increase in computed continuation tokens;
- aggregate p95 JCT degradation no greater than 1%;
- no calibrated load has mean-JCT degradation greater than 1%;
- all arrival claims and final protections pass lifecycle accounting.

The 2% threshold is frozen before the sweep. E1u-1 remains exploratory because
the best intermediate duration is selected from the measured response curve.

## Decision branches

### Intermediate duration passes

Advance to E1u-2. Build a pressure-aware heuristic using queue depth, free KV
blocks, prefix recompute cost, and admission-wait estimate. Contextual ML may be
added only if it closes additional oracle-regret beyond this heuristic on a
separate development split.

### Token savings remain but JCT worsens

Stop passive lease tuning. Advance a joint cache-and-admission mechanism:
`Lease-Aware Continuation Admission`. An arrived continuation with protected KV
receives bounded priority based on lease deadline and recompute value per block.
This branch addresses the feedback loop where a claim consumes cache while its
continuation waits in the GPU queue.

### No token or JCT headroom

Stop continuation-lease optimization for this hardware/workload pair. Preserve
E1j as a controlled runtime-semantic result and report E1u as a boundary study.
Review related work before choosing a new systems mechanism.

## Claim boundary

E1u-1 can establish a physical lease-duration response and development oracle
headroom. It cannot establish contextual-ML value, online policy value, natural
workload prevalence, multi-GPU transfer, or production SLO safety.
