# P4aa/P4ab Baseline Provenance Freeze

Date: 2026-08-07  
Scope: baseline identity, functional provenance, paper-usable naming, and claim boundary  
Verification status: local source and frozen artifacts verified  
Research workflow: `academic-research-suite / experiment-agent`

## 1. Audit conclusion

The three comparison labels are frozen as follows.

| Experiment label | Paper-usable name | Provenance | Current evidence status |
| --- | --- | --- | --- |
| `fixed_observe_c768` | **internal hard-retention control** | Internal control using topology-specific logical TTLs and hard retention | P4aa real-GPU results complete |
| `continuum_v6_c768` in P4aa | **paper-derived Continuum scheduling/retention reproduction with frozen topology TTLs** | Local implementation of the paper-derived program-aware scheduling and soft-retention path; researcher/supervisor TTLs are frozen at 15 s/60 s | P4aa real-GPU results complete |
| P4ab adaptive Continuum arm | **paper-derived Continuum adaptive-TTL reproduction using frozen repaired-v4 calibration** | The same local scheduling/soft-retention path, with the paper-derived adaptive TTL decision rule and a calibration frozen before P4aa | Calibration and CPU decision-path replay complete; real-GPU endpoint comparison pending |

No arm uses author-released Continuum source code. The Continuum labels therefore identify local paper-derived reproductions. The following labels are outside the verified provenance boundary and must not appear in paper claims:

- `exact Continuum`
- `official Continuum implementation`
- `author implementation`
- `SOTA implementation`
- an unqualified `Continuum baseline` when referring to P4aa or P4ab results

The fixed arm is an internal control. It does not carry an external-system or SOTA identity.

This provenance freeze supersedes broader baseline naming in the historical P4aa manifest and handoff. It preserves the original artifact identities, measurements, and failure-inclusive estimators.

## 2. Functional parity audit

| Function | Internal hard-retention control | P4aa frozen-topology-TTL reproduction | P4ab adaptive-TTL reproduction | Audit status |
| --- | --- | --- | --- | --- |
| Local implementation origin | Yes | Yes | Yes | Verified from source and manifests |
| Author source used | No | No | No | Provenance boundary frozen |
| Continuation retention | Hard lease until logical expiry, dependency resolution, or terminal cleanup | Soft TTL protection | Soft TTL protection | Verified in request builder and scheduler integration |
| Logical TTL source | Frozen workflow topology | Frozen workflow topology | Frozen repaired-v4 duration history | Verified |
| Researcher/supervisor TTL | 15 s / 60 s | 15 s / 60 s | Replaced by request-level adaptive TTL | Verified for P4aa; P4ab CPU path verified |
| Program-aware pressure handling | No policy-selected admission victim release is expected under the observe-only hard-retention control | Local v6 program-priority reclaim releases soft owners until capacity is available | Reuses the local v6 program-priority reclaim path | Source verified; P4ab GPU wiring pending |
| Adaptive duration distribution | None | None | Empirical completed-response-to-next-submit gaps | Calibration frozen |
| Adaptive objective | None | None | Select `ttl` to maximize `Pr(D <= ttl) * (prefill_reload_ms + queue_wait_ms * memoryfulness) - ttl` | Controller and unit tests verified |
| Recompute-cost input | Not used for TTL selection | Not used for TTL selection | Same-model P4y prefix-recomputation curve | Calibration metadata verified |
| Queue-wait input | Not used for TTL selection | Not used for TTL selection | Frozen initial value 0 ms; runtime controller supports updates from observed evicted requests | Zero-sample handling verified |
| History fallback | None | None | Per-tool history when sample count exceeds 100, then global history, then 1000 ms cold start | Controller and frozen history verified |
| Natural-retention gate | None | None | Disabled for this comparison (`probability=1`, minimum gate `0`) | Frozen policy input verified |
| Real-GPU endpoint result | Available | Available | Pending | Claim boundary enforced below |

This table establishes functional coverage within the local implementation. It does not establish source-code equivalence with the paper authors' system.

## 3. P4ab calibration freeze

The P4ab calibration uses only the repaired-v4 pre-P4aa matrix. P4aa measurement artifacts are explicitly excluded.

| Calibration item | Frozen value |
| --- | --- |
| Source matrix | `p4z_three_arm_c768_b1_b6_v4` |
| Included cells | 18/18 repaired-v4 cells |
| Gap definition | Completed response `finish_mono` to the same program's next-turn `submit_mono` |
| Total gap samples | 324 |
| `ConductResearch` | 36 samples |
| `frozen_fetch` | 36 samples |
| `frozen_search` | 108 samples |
| `think_tool` | 144 samples |
| History threshold/window | 100 / 512 |
| Ready per-tool histories | `frozen_search`, `think_tool` |
| Global history | Ready, 324 samples |
| Evicted queue-wait samples | 0 |
| Empty queue-wait handling | Frozen initial value 0 ms |
| TTL range | 0--60,000 ms |
| Calibration artifact SHA-256 | `f3933fdb9251fbd7e0876bac1af2817cdd98043fe67dc446e8afc222cbb1acea` |

The 100-sample threshold is a controller configuration inherited from the local Continuum implementation. It is not used as an experiment acceptance gate. Tools below the threshold use the ready global history, allowing the real workload to remain represented without discarding valid samples.

## 4. CPU replay conclusion

CPU replay of the P4aa Continuum request metadata through the frozen P4ab controller produced the following request-level TTL decisions:

| Observed tool | Adaptive TTL decision |
| --- | ---: |
| `frozen_search` | 0 ms |
| `think_tool` | 53.878487 ms |
| `frozen_fetch` | 51.928522 ms |
| `ConductResearch` | 0 or 51.928522 ms, depending on request cost input |

Across the 72 adjacent continuation gaps in the replayed P4aa metadata, the adaptive decisions cover 32/72 gaps, all associated with `think_tool`; the old 15 s/60 s topology TTLs cover 72/72. Estimated adaptive retained token-ms is 0.5664% of the old topology-TTL retained token-ms under this static replay.

This replay verifies a material policy difference and justifies one new GPU comparison. It supplies no JCT, P95, throughput, or SLO-goodput conclusion. Online queue-wait updates after an actual eviction also require the GPU runtime path.

## 5. Comparable claim boundary

The existing P4aa endpoint results remain usable under the frozen names in Section 1:

> On the frozen P4aa real-GPU workload, ACCL improved throughput by 27.2% relative to the internal hard-retention control and by 24.9% relative to our paper-derived Continuum scheduling/retention reproduction with frozen topology TTLs. SLO goodput improved by 58.3% and 29.5%, respectively.

The corresponding failure-inclusive mean/P95 JCT point estimates favor ACCL by 0.64%/4.62% against the internal hard-retention control and by 1.15%/1.52% against the P4aa Continuum reproduction. Their paired 95% confidence intervals cross zero, so these values must be reported as favorable point estimates without a confirmed directional effect.

Each P4aa baseline contains one recorded workflow failure. Both failures remain included in the deadline-censored failure-inclusive endpoints.

The P4aa comparison does not support a claim against an adaptive-TTL Continuum reproduction. P4ab changes the retention policy materially, and its real-GPU endpoints must be measured before making that comparison.

After a P4ab GPU run, the strongest provenance-safe wording is:

> ACCL is compared with our paper-derived Continuum adaptive-TTL reproduction using a frozen repaired-v4 calibration.

Any P4ab endpoint statement must include the calibration artifact identity and the exact local source revision. A favorable P4ab result can support superiority relative to this disclosed reproduction; it cannot establish superiority over the authors' implementation.

## 6. Artifact and source references

| Role | Path | SHA-256 |
| --- | --- | --- |
| P4aa manifest | `results/e1u/p4aa_prospective_matrix_v1_20260806.json` | `c5ad20039335a6eb56df15e36b40cd05cf29937027492d508d0c6fa24ee5db02` |
| P4aa failure-inclusive results | `results/e1u/p4aa_prospective_matrix_result_v1_20260806.json` | `7a45fdf68087168d967dae57bb96869a9e90916c49d71ebee4d207fc180a0f2a` |
| P4aa enriched results | `results/e1u/p4aa_prospective_enriched_result_v1_20260806.json` | `e37fff50b4257da986a1e90311a8d07282512cafec7ba6696b2a1644651b722d` |
| Repaired-v4 calibration source | `results/e1u/p4z_three_arm_c768_paired_results_v4_repaired_20260806.json` | `8163406028ff83b4bb02d9308bc4528c95733841aabd1ff5dde583ddbdbb5c3a` |
| P4ab frozen calibration | `results/e1u/p4ab_continuum_adaptive_calibration_v1_20260807.json` | `f3933fdb9251fbd7e0876bac1af2817cdd98043fe67dc446e8afc222cbb1acea` |
| P4aa request construction | `src/ml_ttl/p4z_odr_topk_online_value.py` | P4aa manifest records the run-time source hash |
| P4ab calibration/replay module | `src/ml_ttl/p4ab_continuum_calibration.py` | `e6d40461a30ac33333fae5dcf46f06a2b051dc1d8b60ac22243f3ccd86852d03` |
| P4ab unit tests | `tests/test_p4ab_continuum_calibration.py` | `73039857b2938b0ba7b9dcfca5a39654157f2403ac86669225a3e3df551b9d67` |
| Local adaptive TTL controller | `../offload/core/continuum_ttl.py` | `4f7661afaa5b7f0a2fff85aa745e814c2cf036def71ba74755cffbcf8640806d` |
| Local vLLM retention integration | `../offload/integrations/vllm_current_continuum.py` | `3c217e6016f616729ae1aa0305a690a64cc2f8463ad010c9c9b3a08d589a0d23` |
| Paper-derived equation record | `docs/RESEARCH_PLAN.md` | See the Continuum TTL objective and fallback definition |

Relative paths in this table are rooted at `ML-TTL`, except paths beginning with `../offload`, which are rooted at the shared `cagent-work` directory through the shown relative traversal.
