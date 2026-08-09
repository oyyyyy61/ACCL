# Revised Paper Mainline: Phase-Aware Continuation Cache Control

## Central observation

A continuation cache crosses two decision phases. Before a continuation arrives,
the system is uncertain whether and when reuse will occur. After arrival, reuse
is known, while GPU admission delay and cache contention determine whether
continued residency is worthwhile. A single wall-clock TTL conflates these
phases.

## Main research question

Can phase-aware continuation-cache control reduce multi-Agent workflow
completion time by combining uncertain pre-arrival retention with bounded
post-arrival protection, under explicit GPU-pressure and tail-latency
constraints?

## Current evidence

- E1j repaired the arrival-to-admission semantic gap and improved mean workflow
  JCT by 6.21% in a controlled 9-workflow, `max_num_seqs=1` setting.
- E1u-0 v1 found a sharp service transition between 2.5 and 3.3 workflows/s.
  P95 queue wait increased from at most 0.734 ms to 2185.680 ms.
- At 3.3 workflows/s, protected arms computed 6.8%-11.7% fewer continuation
  tokens than unprotected LRU, while their mean JCT was higher. These arm-level
  differences are diagnostic because E1u-0 did not freeze a policy comparison.

Together, these results motivate pressure-aware post-arrival control and show
why cache-hit rate or recompute reduction alone cannot serve as the objective.

## Contribution ladder

1. **Semantic decomposition:** define `PRE_ARRIVAL`, `ARRIVED`, `QUEUED`, and
   `ADMITTED_OR_CANCELLED` continuation-cache states.
2. **Physical characterization:** measure lease-duration response across
   sub-saturation, knee, and overload regimes.
3. **Mechanism:** choose between passive pressure-adaptive leasing and joint
   lease-aware admission according to the frozen E1u-1 gate.
4. **Prediction:** use ML only where an oracle-regret analysis shows incremental
   value over per-tool and pressure heuristics.
5. **Safety:** enforce bounded claims, immediate release, forced-eviction
   fallback, and p95/JCT guardrails.

## Role of the original ML idea

The original idea remains useful in the uncertain phase. Task attributes,
workflow topology, tool parameters, network or local-runtime state, and GPU load
can estimate continuation arrival and value. The model must predict a decision-
relevant target: expected end-to-end value under admission delay and pressure.
Local tool duration alone is insufficient for join workflows and overloaded
queues.

## Paper claim hierarchy

The primary claim should concern phase-aware continuation-cache control under
calibrated load. A secondary claim may concern ML-based estimation if it beats a
strong pressure heuristic prospectively. E1j's 6.21% remains scoped controlled
evidence until reproduced under the E1u protocol.

## Stop rules

- Do not tune contextual-TTL thresholds on E1g-E1t again.
- Do not promote diagnostic per-arm E1u-0 differences to policy gains.
- Stop passive lease work if E1u-1 has less than 2% oracle headroom.
- Stop ML integration if it cannot improve the heuristic's oracle regret on a
  separate development set.
- Use a new workflow split for the final prospective evaluation.
