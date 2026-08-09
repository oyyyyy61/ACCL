# P4ab Latency and Mechanism Diagnosis

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Stage: post-experiment diagnostic synthesis
- Origin Date: 2026-08-09
- Version Label: p4ab_latency_mechanism_diagnosis_v1
- Verification Status: ANALYZED
- Input Coverage: 16/16 c512 matrix cells; six diagnostic families complete in
  4/4 cells for every arm
- Primary Artifact SHA256:
  `3b7fcfa8af96bd68eaae701095361984026f16226933580a9008b290c0ec735d`

## Question

Why do ACCL's lower TTFT and recomputation relative to the paper-derived
Continuum-adaptive reproduction fail to produce lower mean/P95 JCT and higher
throughput/goodput in P4ab c512?

## Complete latency accounting

For request-level telemetry, use:

```text
wall ~= admission wait
       + (TTFT - admission wait)
       + decode
       + client/runtime residual
```

TTFT already contains admission wait. Weighted TPOT equals decode time divided
by generated-token intervals and must not be added as another latency term.

For ACCL-aware, the aggregate request means are 340.85 ms admission wait,
487.32 ms TTFT, 146.47 ms from admission to first token, 4197.86 ms decode, and
9.42 ms residual. Weighted TPOT is 27.81 ms/token.

## Selection-to-endpoint path

| Diagnostic, ACCL relative to comparator | Criticality-blind dev arm | Continuum-adaptive | Fixed |
|---|---:|---:|---:|
| Mean TTFT | -11.94% | -14.30% | -25.14% |
| Weighted TPOT | -2.16% | +4.91% | +1.17% |
| Active-sequence occupancy | -2.18% | +0.14% | +9.62% |
| Retained block-ms | +10.48% | +4279.83% | -26.60% |
| All computed prompt tokens | -2.04% | -5.07% | +8.92% |
| Eviction-conditioned recompute tokens | -19.12% | -54.09% | n/a |
| GPU-seconds/workflow | +2.24% | +1.64% | +2.70% |

The Continuum-adaptive comparison has a clear early-service mechanism signal:
ACCL reaches first token sooner and performs less eviction-conditioned
recomputation. The 4.91% TPOT penalty operates across longer decode stages and
can outweigh a roughly 0.16 s TTFT gain per request.

Workflow-stage means localize the remaining difference:

| Stage | ACCL-aware (ms) | Continuum-adaptive (ms) | ACCL minus comparator (ms) |
|---|---:|---:|---:|
| `researcher` | 2943.90 | 3250.38 | -306.48 |
| `compress_research` | 8565.58 | 9548.70 | -983.12 |
| `brief` | 4168.37 | 4805.43 | -637.06 |
| `supervisor` | 3620.24 | 3150.43 | +469.81 |
| `final_report_generation` | 22079.90 | 19814.10 | +2265.80 |

ACCL saves time in researcher, compression, and brief stages. The final-report
and supervisor penalties exceed those savings, yielding a 1.30 s pooled mean
JCT disadvantage. This points to long-stage decode/service variation and the
placement of recomputation on critical continuations as the immediate limiting
factors.

## Actual victim and recomputation audit

ACCL-aware releases 18 retained-owner generations:

- 9 off-critical
- 5 critical backbone/fan-in
- 4 critical winners

Eviction-conditioned recomputation covers 13 requests and 15114 prompt tokens.
Critical paths account for 9 requests and 11587 tokens; off-critical paths
account for 4 requests and 3527 tokens. Thus 50% of realized victims and 76.7%
of eviction-conditioned recomputation tokens are critical under this workload.

This evidence confirms that current P4ab exposure does not consistently realize
the intended trade of bounded off-critical recomputation for critical
continuation protection. It also explains why reducing total recomputation
relative to Continuum-adaptive can coexist with weak end-to-end performance:
the location of recomputation and decode cost matters more than the total alone.

## Evidence, inference, and next decision

Evidence:

- all four arms complete 12/12 workflows and have complete token telemetry;
- ACCL improves TTFT and recomputation relative to Continuum-adaptive;
- ACCL has a weighted TPOT and final-report-stage penalty;
- critical victims and critical recomputation remain substantial;
- formal v1.1 aware/blind actions contain no victim identity treatment contrast;
- v1.3 identity contrasts also change reclaimed capacity by 48--51 blocks.

Inference:

- the P4ab endpoint direction cannot be explained by total recomputation volume
  alone;
- current data do not isolate the benefit of criticality-aware lease identity;
- broad retuning of the v5 ranking has no evidentiary basis from this result.

Decision:

Run one development-only aware versus capacity-matched victim-identity canary.
Hold workload, arrival trace, server configuration, v5 ranking, release count,
admission-flip success, and reclaimed capacity fixed within one KV block. Require
an applied identity contrast and report the residual block difference. Expand
to c480 and additional real branching workflows only after this canary produces
both a valid identity contrast and a favorable endpoint/mechanism direction.

## Reproduction

```bash
PYTHONNOUSERSITE=1 \
PYTHONPATH=/home/data/25_oyzx/cagent-work/ML-TTL/src:/home/data/25_oyzx/cagent-work:/home/data/25_oyzx/Agentrix/vllm \
/tmp/odr-audit-UhVpM9/venv/bin/python \
  -m ml_ttl.p4ab_branching_pressure_summary \
  --results-root /home/data/25_oyzx/cagent-work/ML-TTL/results/e1u_p4ab_branching_pressure_established_v1_1_20260807 \
  --matrix-manifest /home/data/25_oyzx/cagent-work/ML-TTL/results/e1u/p4ab_branching_pressure_established_matrix_v1_1_20260807.json \
  --output /home/data/25_oyzx/cagent-work/ML-TTL/results/e1u/p4ab_branching_pressure_established_enriched_result_v1_2_20260809.json
```

