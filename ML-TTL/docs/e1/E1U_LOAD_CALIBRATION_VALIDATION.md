# E1u-0 Load Calibration Validation

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Origin Date: 2026-07-31
- Verification Status: V1_VALID_HOLD; V2_GPU_BLOCKED_BEFORE_COLLECTION
- Version Label: e1u0_load_calibration_validation_v1
- Overall Confidence: HIGH for v1 execution integrity; CAUTION for regime
  selection until v2 completes

## V1 execution verdict

`HOLD_LOAD_CALIBRATION`

The run completed 20/20 sessions and 300/300 workflow executions. Every artifact
in the result manifest passed SHA-256 verification. Workflow population,
excluded-ID separation, local-tool result reproduction, open-loop arrival lag,
immediate tool start, absence of synthetic pressure, bounded arrival-claim
accounting, and final protection cleanup all passed.

The only failed gate was the overload-span ratio:

- estimated capacity: 2.523994 workflows/s;
- selected sub-saturation: 1.0 workflows/s, 0.396x capacity;
- selected knee: 2.5 workflows/s, 0.990x capacity;
- selected overload: 3.3 workflows/s, 1.307x capacity;
- frozen overload requirement: at least 1.35x capacity.

The miss was 0.043 in capacity-ratio units. No gate threshold was changed.

## Observed load transition

| Offered load | Median realized throughput | Max P95 queue wait | Max overlap | Max P95 workflow JCT |
|---:|---:|---:|---:|---:|
| 1.0 | 1.046 wf/s | 0.827 ms | 1 | 387.033 ms |
| 1.6 | 1.642 wf/s | 0.724 ms | 1 | 390.442 ms |
| 2.1 | 2.140 wf/s | 0.719 ms | 1 | 389.811 ms |
| 2.5 | 2.524 wf/s | 0.734 ms | 1 | 386.391 ms |
| 3.3 | 2.289 wf/s | 2185.680 ms | 9 | 3988.495 ms |

The v1 grid located a sharp transition between 2.5 and 3.3 workflows/s even
though its highest offered rate narrowly missed the numerical overload-span
gate.

## Diagnostic cache signal

At 3.3 workflows/s, protected arms computed 17,248-18,208 continuation tokens,
compared with 19,536 under unprotected LRU. Their mean workflow JCT ranged from
2203.150 to 2256.872 ms, compared with 1901.717 ms under unprotected LRU. Their
P95 continuation queue wait ranged from 1822.105 to 2185.680 ms, compared with
924.334 ms under unprotected LRU.

These values show a recomputation-versus-contention conflict worth testing.
They cannot establish a policy effect because E1u-0 retained four diagnostic
arms only to bracket policy-dependent capacity, used one session per cell, and
did not freeze an arm comparison.

## V2 extension

V2 preserves the complete v1 result as a SHA-256 frozen input and adds exactly
one offered rate at 3.8 workflows/s. It expects 24 sessions and 360 workflow
executions. The original 1.35x overload gate remains unchanged.

V2 passed four targeted tests, the complete 222-test suite, syntax compilation,
and static preflight. Its first physical launch failed before engine startup and
before any session was collected because another user's Qwen2.5-VL-7B training
occupied approximately 10.7 GiB of the RTX 4090. No v2 result directory was
created. This is an external resource conflict and carries no experimental
evidence.

## Next decision

1. Run the frozen v2 command after the GPU is free.
2. If v2 passes, freeze 1.0, 2.5, and 3.8 workflows/s (or the mechanically
   selected rates recorded in its result) for E1u-1.
3. Execute the lease-response sweep in `E1U1_LEASE_RESPONSE_PROTOCOL.md`.
4. Choose passive pressure-adaptive leasing or lease-aware continuation
   admission using the frozen E1u-1 decision branches.

## Reproducibility

- V1 result SHA-256:
  `02ccc5eaefa1958fedad9dff73c9bccb4a0f6b174ab12aa4d886e1d5afba779a`
- V1 raw-session SHA-256:
  `5fa733d01bc3d0497ef1522c6a06253dda6a0969c7f3007072c2a2671870fcc8`
- V2 config SHA-256:
  `df7109cc515cf2afa92f8b5e6a60917270b7b6b56f26801e3f2eb2245bf3fc48`
