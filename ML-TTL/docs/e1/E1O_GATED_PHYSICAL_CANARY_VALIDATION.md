# E1o Frozen-Gate Physical Canary Validation

## Outcome

Run `e1o_20260730_qwen3_8b_single_4090_frozen_gate_canary_v1` completed 18
trials in 33.20 seconds and returned
`READY_FOR_BOUNDED_CONFIRMATORY_PHYSICAL_AB`.

All 13 integrity checks passed. The run reproduced every local-tool match count
and paired continuation branch, applied the frozen fallback/retain actions,
registered bounded physical TTL blocks, released all 64 claimed blocks in each
arm, issued no claim for an unselected object, recorded zero forced eviction,
kept CPU offload disabled, and cleared all final protections.

## Descriptive performance

| Arm | Mean workflow JCT (ms) | Computed continuation tokens | Cached continuation tokens |
| --- | ---: | ---: | ---: |
| per-tool value | 873.750 | 10,464 | 2,176 |
| raw conditional | 881.925 | 10,960 | 1,680 |
| gated conditional | 874.933 | 10,464 | 2,176 |

Gated conditional reduced computed tokens by 496 and improved mean JCT by 6.99
ms relative to raw conditional in this canary. Gated conditional was 1.18 ms
slower on average than per-tool, with a 0.13 ms median paired gain. These values
remain descriptive because the sample has six mechanism-selected workflows and
one repeat.

## Interpretation

The result validates the physical control path required for the research claim:
the frozen ML gate can choose between raw conditional and per-tool TTL actions,
and those choices propagate to auditable continuation-cache registration and
arrival claims without changing workflow branches.

The canary provides no powered latency conclusion. E1p therefore freezes twenty
new label-blind workflows, excludes all canary workflows, adds two order-reversed
repeats, and uses a workflow-cluster bootstrap interval over 120 trials.

## Current status

E1p static and host preflight passed. Execution is waiting for the shared RTX
4090 to be released by an unrelated Qwen2.5-VL training job. That process was
left untouched to avoid OOM and cross-workload measurement contamination.
