# P0b-1 Hard-Lease Lifecycle Validation

## Material Passport

- Origin: academic-research-suite / experiment-agent workflow
- Evidence boundary: `ACCL_RESEARCH_HANDOFF_20260731.md`
- Validation date: `2026-07-31`
- Status: `VERIFIED_CPU_CONFORMANCE`
- Gate decision: `GO_P0B1_WITHIN_FROZEN_SCOPE`
- Next gate: `P0B2_ADMISSION_COUNTERFACTUAL`
- Hardware: CPU-only, offline, GPU hidden

## Frozen Scope

The result covers unitary native FullAttention, decoder-only, one adjacent
parent-child edge, no connector, no stream prefill, no resumable request, no
encoder input, no hybrid cache group, and no concurrent parent edge. Hard-mode
policy fallback makes the scientific run invalid and cannot contribute
treatment evidence.

## Source Freeze

| Material | SHA-256 |
|---|---|
| `vllm/v1/core/block_pool.py` | `1ad7e02efad66ce0c3b432333666782f5d38f3702fd8dcc33a0eda0dd9e0e641` |
| `tests/v1/core/test_hard_kv_lease.py` | `975e5f6b17d71493dfc1ef6f534665942e4b6118f29f90484ff6c353ece5abac` |
| `tests/v1/core/utils.py` | `d6c6aa0f6851177d73fc882bcbe9d6e917d44e0c57b8c4d90eb790146f18d02b` |
| adapter | `d56f81e8ac5cebb73f1c2ba76dfe0d887895487f84b35745374677d38cd2b861` |
| adapter tests | `3697b06a4ecde2f4f78a25d8f6ce92be62b8d4081cc4d3a5a31de12666abaa0b` |

Agentrix/vLLM HEAD is
`2e5d72fa44e29cdae21023d6cd4de03bdba9bfbd`; the research checkout HEAD is
`089b122770af81dbca40b63f23de344902fdb432`. Relevant files remain modified or
untracked in the pre-existing dirty worktrees, so this result attaches to the
hashes above.

## Frozen Command

Run from `/home/data/25_oyzx/Agentrix/vllm`:

```bash
/usr/bin/timeout 300s /usr/bin/env \
  PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=/home/data/25_oyzx/Agentrix/vllm:/home/data/25_oyzx/cagent-work \
  .venv/bin/python -m pytest \
  /home/data/25_oyzx/cagent-work/offload/tests/test_current_continuum_adapter.py \
  tests/v1/core/test_hard_kv_lease.py \
  tests/v1/core/test_ttl_prefix_cache_retention.py \
  tests/v1/core/test_gpu_lifecycle_accounting.py \
  tests/v1/core/test_deferred_block_free.py -q
```

Agentrix precedes the research checkout on `PYTHONPATH` so the scheduler fixture
has one unambiguous source.

## Results

- Static lint: pass.
- Format check: pass; four files already formatted.
- New fault-injection subset: `9 passed`, `38 deselected`.
- Complete adapter file: `47 passed`.
- Full repeat 1: `131 passed`, 15 warnings, 18.07 s.
- Full repeat 2: `131 passed`, 15 warnings, 17.98 s.
- Hashes were unchanged between the two full repetitions.
- Warnings were 14 Torch JIT deprecations and one tokenizer deprecation.

Earlier `116 passed` and `122 passed` repetitions exposed post-pass lifecycle
gaps and remain historical regression records only. They do not contribute to
the final gate.

## Verified Claims

| Claim | Result |
|---|---|
| Lease-only references cannot bootstrap a new lease | Verified |
| Hard and soft protection cannot overlap on one selected generation | Verified |
| Policy failure cannot skip base detach or corrupt a finish batch | Verified |
| Post-base telemetry failure returns a minimal payload and latches invalidity | Verified |
| Add and source rollback preserve the primary error and exact recovery handle | Verified |
| Admission release failure preserves SchedulerOutput and exact lease state | Verified |
| Reset/shutdown close active leases and clear terminal/compacted handles | Verified |
| Terminal request state and arrival entries are reclaimed at the safety barrier | Verified |
| Canonical event order and exact batch-local grouping by `lease_id` | Verified |
| Positive real scheduler witness remains scientifically valid | Verified |

## Claim Ceiling

This CPU gate validates scheduler metadata, reference ownership, failure
recovery, and bounded lifecycle state. It does not validate GPU tensor contents,
kernel execution, cross-drain runner persistence, scheduler admission reversal,
multi-workflow latency, or critical-path benefit.

## Decision

P0b-1 is complete within the frozen scope. Advancing to P0b-2 is worthwhile
because the mechanism can now be measured without known lifecycle corruption.
P0b-2 must still demonstrate that releasing a selected lease changes KV
admission after accounting for both newly free capacity and candidate-prefix
overlap. GPU and pressure performance runs remain paused until that
side-effect-free counterfactual gate passes.
