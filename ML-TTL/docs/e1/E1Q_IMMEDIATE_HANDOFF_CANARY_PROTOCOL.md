# E1q Immediate-Handoff Measurement Canary Protocol

## Purpose

E1q validates the physical measurement path before another TTL policy comparison. E1p submitted all three prefix loads, waited for the group, and then launched tools. With `max_num_seqs=1`, the first Agent's TTL included later Agents' serialized prefix-load time. E1q starts each Agent's real local `rg` operation immediately after that Agent's own prefix request returns.

## Frozen design

- Model and device: Qwen3-8B on one RTX 4090.
- Cache geometry: 256 blocks, 16 tokens per block, `max_num_seqs=1`.
- Policies: per-tool value, raw conditional, gated conditional.
- Workflows: six mechanism-selected E1p workflows covering join fallback, race fallback, join retain, race retain, and screen retain.
- Repeats: three cyclic arm-order rotations; each policy occupies each execution position once per workflow, for 54 physical trials.
- Pressure: `[1024, 1024, 1024, 496]` tokens, launched after the first Agent load completes.
- Tool: the frozen local corpus and real `rg` invocation used by E1n/E1p.
- CPU offload: disabled.

## Measurement validity gates

The gates are frozen before GPU execution:

1. All 54 trials and 18 same-action pairs are present.
2. At least 90% of same-action pairs have identical per-Agent computed/cached token signatures.
3. The absolute mean JCT difference across same-action pairs is at most 5 ms.
4. The p95 delay from each Agent's load completion to its tool process start is at most 5 ms.
5. Frozen tool outputs, branch choices, TTL actions, registration, arrival claims, forced-eviction counters, final protections, and disabled CPU offload pass integrity checks.

The canary validates measurement fidelity. Arm-level performance is descriptive and cannot establish policy superiority.

## Decision

- `HANDOFF_VALIDATED_FOR_NEW_CONFIRMATORY_AB`: all integrity and measurement gates pass. A fresh, independently selected formal physical A/B can proceed.
- `HOLD_AND_DIAGNOSE_HANDOFF_MEASUREMENT`: at least one gate fails. Diagnose timing or runtime state before collecting another formal policy comparison.
