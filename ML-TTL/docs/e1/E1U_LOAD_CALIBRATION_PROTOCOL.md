# E1u-0 Open-Loop Load Calibration Protocol

## Purpose

Calibrate sub-saturation, capacity-knee, and overload regimes before any
phase-aware lease policy is developed. This experiment cannot support a policy
performance claim and cannot select TTL actions.

## Population

- Fifteen workflows are selected by a new frozen SHA-256 seed from the E1n
  conflict population.
- Every E1p and E1t workflow is excluded before selection.
- The sample is a development population for load calibration only.

## Runtime

- One Qwen3-8B model on one RTX 4090.
- 256 GPU KV blocks, `max_num_seqs=4`, no CPU offload.
- Real local search operations and immediate per-Agent handoff.
- Four frozen diagnostic arms are retained to bracket policy-dependent service
  capacity; no arm comparison is reported.
- One pass at 1.0, 1.6, 2.1, 2.5, and 3.3 offered workflows/s.
- Twenty sessions and 300 workflow executions are expected.

## Regime selection

The capacity estimate is the maximum median realized throughput over the five
load levels, taking the median across the four fixed arms. Three distinct tested
rates are selected mechanically as the nearest rates to 0.5x, 1.0x, and 1.5x
that capacity estimate.

Calibration passes only if:

- all session, workflow, tool, handoff, arrival, claim, and cleanup integrity
  checks pass;
- the selected sub-saturation point lies within 0.3x-0.7x capacity;
- the selected knee lies within 0.8x-1.2x capacity;
- the selected overload point is at least 1.35x capacity.

## Claim boundary

E1u-0 selects load conditions for the next oracle experiment. Per-arm throughput,
JCT, token, or cache differences are diagnostic only. The run cannot establish
adaptive-lease value, contextual-ML value, production SLO safety, or natural
workload prevalence.

## Frozen v2 extension

The first physical pass completed every integrity check but selected 3.3
workflows/s as only 1.307x its measured capacity, below the frozen 1.35x overload
gate. That point already produced a queueing transition, with P95 queue wait
rising from 0.734 ms at 2.5 workflows/s to 2185.680 ms at 3.3 workflows/s.

The v1 configuration and result remain immutable. A v2 extension adds exactly
one offered-load point at 3.8 workflows/s and changes no policy, workflow,
runtime, cache, or gate parameter. V2 therefore expects 24 sessions and 360
workflow executions. It remains a load-calibration experiment with no policy
performance claim.
