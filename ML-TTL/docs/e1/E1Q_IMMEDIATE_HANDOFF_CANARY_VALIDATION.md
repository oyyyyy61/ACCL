# E1q Immediate-Handoff Canary Validation

## Run

- Run ID: `e1q_20260730_qwen3_8b_single_4090_immediate_handoff_canary_v1`
- Trials: 54 across six workflows and three cyclic arm orders.
- Status: `HOLD_AND_DIAGNOSE_HANDOFF_MEASUREMENT`.
- Runtime integrity: all 15 checks passed.

## Findings

- Per-Agent handoff was repaired: 162 load-to-tool-start observations had mean 0.383 ms, p95 0.971 ms, and maximum 1.272 ms.
- Same-action token signatures agreed in 17/18 pairs (94.44%), above the frozen 90% gate.
- The full same-action mean JCT difference was -5.372 ms, narrowly outside the frozen absolute 5 ms gate.
- One screen/retain pair caused the failure. Raw conditional recomputed 1008 additional tokens and was 90.724 ms slower than the identical gated action.
- Across the 17 token-agreeing controls, mean JCT difference was -0.352 ms and the range was [-3.177, 4.737] ms.

## Diagnosis

The v1 harness launched all four synthetic pressure requests concurrently before submitting the first tool operation to the executor. A continuation could be created within its 40 ms TTL at the client while its core-side `add_request` and arrival claim were delayed behind the pressure burst. The single mismatch showed this signature: client continuation submission at 8.657 ms, zero claimed blocks, and a full prefix recomputation.

This result validates the per-Agent tool handoff and reveals a second workload-model confound in pressure arrival. It does not evaluate ML policy benefit.

## Corrective canary

The corrected canary preserves workflows, arms, cache geometry, pressure volume, and all frozen gates. It changes pressure arrival to an explicit 10 ms interarrival process and submits the real tool to the local executor before starting pressure. This isolates TTL behavior from an undocumented four-request control-plane burst.
