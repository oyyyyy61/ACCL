# E1r Measurement Reliability Validation

## V1 result

- Run ID: `e1r_20260730_qwen3_8b_single_4090_measurement_reliability_v1`.
- 216 trials and 72 same-action pairs completed with all runtime-integrity checks passing.
- Handoff p95 was 0.678 ms; token agreement was 80.56%.
- Mean computed-token bias was 28 tokens with 90% CI [-56, 112], passing both token gates.
- Mean JCT bias was 2.856 ms with 90% CI [-4.746, 10.499]. The upper bound exceeded the frozen 10 ms equivalence margin by 0.499 ms.
- Status: `HOLD_MEASUREMENT_RELIABILITY`.

## Interpretation

The remaining variance comes from sparse full-prefix hit flips of 1008 computed tokens, producing approximately 90 ms JCT changes. These events occur in both directions. Three workflows showed no token mismatch; join and screen cases near TTL/cache-pressure boundaries carried the variance.

Using the observed 40.37 ms paired JCT standard deviation, a 90-pair replication provides approximately the required precision for a 10 ms equivalence margin under a conservative 3 ms mean bias. E1r v2 therefore uses 15 repeats and 270 trials while preserving every threshold and mechanism setting.

## V2 powered result

- Run ID: `e1r_20260730_qwen3_8b_single_4090_powered_measurement_reliability_v2`.
- 270 trials, 90 same-action pairs, and all runtime-integrity checks passed.
- Handoff p95 was 0.702 ms and the maximum was 3.294 ms.
- Token-signature agreement was 82.22%, passing the 80% floor.
- Mean computed-token bias was 0 tokens with 90% CI [-78.4, 78.4].
- Mean JCT bias was 0.233 ms with 90% CI [-6.609, 6.946].
- Status: `MEASUREMENT_RELIABILITY_CONFIRMED`.

The powered replication resolves the measurement HOLD for the six diagnostic workflows. Full-prefix hit flips remain observable and topology-dependent, so future policy comparisons must retain repeated randomized blocks and report mean and tail effects. E1r does not estimate gated-policy benefit.

## Next experiment

Use a fresh label-blind workflow sample excluded from all E1o-E1r physical measurements. Run the corrected per-Agent handoff and 10 ms paced pressure process with six cyclic repeats. The primary estimand is the intention-to-treat gated-versus-per-tool mean workflow completion-time difference with workflow-cluster uncertainty; computed continuation tokens and p95 completion time remain guardrails. Same-action gated/control comparisons stay embedded as measurement controls.
