# P0b-1 BlockPool Subgate Validation

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Amendments: v1.1-v1.5
- Validation Date: `2026-07-31`
- Verification Status: `VERIFIED`
- Gate Decision: `BLOCKPOOL_SUBGATE_GO`
- Overall P0b-1 Decision: `HOLD_PENDING_ADAPTER_AND_REAL_SCHEDULER`
- Hardware: CPU-only; `CUDA_VISIBLE_DEVICES=` and
  `torch.cuda.is_available() == False`

## 1. Source Freeze

### Agentrix/vLLM checkout

- HEAD: `2e5d72fa44e29cdae21023d6cd4de03bdba9bfbd`
- Branch: `codex/forkattention-offload-adapt`
- Relevant status:
  - ` M vllm/v1/core/block_pool.py`
  - `?? tests/v1/core/test_hard_kv_lease.py`
- `vllm/v1/core/block_pool.py` SHA-256:
  `82c8d3ceb6bfacf5a66c77f32ad964dc446206064207bb8a2825f5e770288c26`
- `tests/v1/core/test_hard_kv_lease.py` SHA-256:
  `b35375277458c382053f9100f5fad927e5b1dd2fb52a8604c1b5eda2f17ac884`

### Research checkout

- HEAD: `089b122770af81dbca40b63f23de344902fdb432`
- Branch: `kv-offloading`
- Relevant status: `?? ML-TTL/docs/e1/`

The worktrees were already dirty. No unrelated change was reverted or included
as verified P0b-1 evidence.

## 2. Environment

- Python: `3.12.13`
- pytest: `9.1.1`
- torch: `2.11.0+cu130`
- CUDA available: `False`
- Imported BlockPool:
  `/home/data/25_oyzx/Agentrix/vllm/vllm/v1/core/block_pool.py`

The environment probe also reported a missing optional `vllm._qutlass_C` and no
CUDA runtime. Neither condition entered the CPU test path.

## 3. Preserved Failure

The first pre-test static gate failed before pytest:

```text
ruff check: one E501 at block_pool.py:2324
ruff format --check: two files required formatting
git diff --check: pass
```

`P0B1_HARD_LEASE_LIFECYCLE_AMENDMENT_V1_5.md` authorized a formatting-only
correction. This failed static pass is retained and does not count toward the
two conformance repeats.

## 4. Static Verification

The following commands passed after the v1.5 correction:

```bash
.venv/bin/ruff check \
  vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
.venv/bin/ruff format --check \
  vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
git diff --check -- \
  vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
```

Observed results were `All checks passed`, `2 files already formatted`, and an
empty diff-check output.

## 5. Frozen CPU Command

Both repetitions ran as separate processes with no source edit between them:

```bash
/usr/bin/timeout 180s /usr/bin/env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= \
  .venv/bin/python -m pytest \
  tests/v1/core/test_hard_kv_lease.py \
  tests/v1/core/test_ttl_prefix_cache_retention.py \
  tests/v1/core/test_gpu_lifecycle_accounting.py -q
```

Results:

| Repeat | Result | Pytest time | Process wall time | Warnings |
|---|---:|---:|---:|---:|
| 1 | 71 passed | 9.63 s | 13.92 s | 14 |
| 2 | 71 passed | 9.55 s | 13.83 s | 14 |

All warnings were Torch JIT deprecation warnings.

## 6. Claim-Evidence Boundary

| Claim | Status | Evidence |
|---|---|---|
| Epoch/sequence handles remove owner-generation growth | Verified | Handle identity and malformed/wrong/future negatives |
| Active handles and detailed tombstones are bounded | Verified | Active-cap and `cap + 1` compaction cases |
| Compacted replay cannot mutate a reused generation | Verified | Full-state digest before and after replay |
| One on-time renewal adds no physical reference | Verified | Ref-count and per-generation event sequence |
| Late arrival cannot revive an expired handle | Verified | Explicit expiry followed by empty renewal |
| Duplicate renewal cannot extend a handle repeatedly | Verified | Second renewal is a full-state no-op |
| Terminal cleanup survives an otherwise full event buffer | Verified | Reserved terminal capacity and exact release delta |
| Event rows carry per-generation lineage and deduplicable set scope | Verified at BlockPool API | Lineage/event assertions with one aggregate ID |
| Invalidation corruption fails before cache-map mutation | Verified | Reservation-ledger corruption negative |
| Existing P0a, soft TTL, and GPU lifecycle CPU regressions remain green | Verified | Frozen 71-test suite |
| Adapter binds exact adjacent parent-child lineage | Unverified | Adapter hard path not implemented under this freeze |
| Real scheduler acquires before detach and releases after successor hit refs | Unverified | Production-boundary witness pending |
| Multi-workflow performance or critical-path benefit | Unaddressed | Requires later harness and pressure experiments |

## 7. Decision

The BlockPool subgate is worth carrying forward. The mechanism now has bounded
replay state, a bounded one-renewal lifetime, terminal logging capacity, exact
generation ownership, and auditable set effects. These results remove the P0a
runtime-state blockers without establishing scheduler causality.

P0b-1 remains on HOLD until the hard-only adapter path, exact lineage negatives,
event-consumer closure, and a real CPU scheduler lifecycle witness pass twice.
GPU and multi-workflow performance runs remain paused.
