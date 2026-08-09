# P0 Hard-Lease Conformance Validation

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Effective Protocol: `p0_hard_lease_conformance_v1.6` pending reverification
- Validated At: `2026-07-31T19:46:56+08:00`
- Evidence Cutoff: `2026-07-31`
- Verification Status: `HOLD_P0A_REVERIFY` after post-pass ownership audit
- Scheduler Status: `HOLD_P0B_SCHEDULER_INTEGRATION`
- Performance Status: unverified
- Hardware Used: CPU only; CUDA unavailable to the test process

## 1. Decision

The earlier `P0a = GO` decision is withdrawn pending v1.6 reverification.

Post-pass review found that an existing hard-lease reference could satisfy the
v1.1 live-reference check for a new owner after the source request detached.
Amendment v1.6 requires a non-hard reference at every acquisition boundary and
adds an atomic lease-only-bootstrap negative. The v1.5 results below remain a
historical record for their covered cases.

`P0b = HOLD` until hard-lease expiry and terminal transitions are attached to a
fixed scheduler boundary, hard-lease events are auditable, tombstone state is
bounded, and a real waiting request demonstrates a controlled
`KV_BLOCKED -> admitted` transition.

It is worth continuing to P0b. P0a produced positive set-marginal reclaimability
and an actual same-state block-allocation flip, so the physical premise required
by ACCL is feasible. No multi-workflow JCT or policy-benefit inference follows
from this result.

## 2. Executed Command

```bash
.venv/bin/python -m pytest \
  tests/v1/core/test_hard_kv_lease.py \
  tests/v1/core/test_ttl_prefix_cache_retention.py \
  tests/v1/core/test_gpu_lifecycle_accounting.py -q
```

Final source-freeze executions:

| Run | Exit | Result | Wall time reported by pytest |
|---|---:|---|---:|
| v1.5 run 1 | 0 | 57 passed, 75 warnings | 8.52 s |
| v1.5 run 2 | 0 | 57 passed, 75 warnings | 8.23 s |

Warnings were limited to unavailable NVML/CUDA in the CPU environment and
Torch JIT deprecation notices. No GPU experiment ran.

## 3. Preserved Development Record

Passing tests did not automatically trigger advancement. Independent review
found contract gaps after several green executions; each change was recorded in
a prospective amendment before the next run.

| Effective version | Observation | Review-driven change before advancement |
|---|---|---|
| v1 | 33 passed | Require live request refs; pure free query; full ownership preflight. |
| v1.2 | 54 passed | Move deadline validation before mutation; close leases on invalidation. |
| v1.3 run 1 | 56 passed | Preserve unhashed-first free-queue ordering after invalidation. |
| v1.4 run 1 | 56 passed | Fail closed on corrupt active-block free-list membership. |
| v1.5 runs 1-2 | 57 passed twice | Preliminary P0a freeze; later post-pass review found lease-only bootstrap. |
| v1.6 | pending | Require a non-hard live reference and reverify the full gate. |

This sequence is evidence that test-count success alone was insufficient. The
go decision uses the amended contract, direct state assertions, regression
coverage, two identical final executions, and independent diff review.

## 4. Claim-Evidence Ledger

| Claim | Decision | Evidence and boundary |
|---|---|---|
| P0-C1 hard occupancy | verified | Lease-only blocks retain `ref_cnt == 1`, remain absent from the free queue, and reduce allocatable capacity exactly. |
| P0-C2 exact set-marginal release | verified | Individual, overlapping, live-reference, and batch cases satisfy predicted `M(S) == observed free delta` with zero tolerance. |
| P0-C3 allocation flip | verified at allocator level | A two-block allocation fails while the lease holds capacity and succeeds after release with no other allocator mutation. |
| P0-C4 scheduler admission flip | unverified | No production scheduler boundary, blocking-reason event, or next-opportunity request admission has been tested. |
| P0-C5 multi-workflow benefit | unaddressed | No GPU, load, JCT, throughput, or computed-token measurement belongs to P0a. |

Additional verified safety properties include generation replay protection,
batch-release conservation, counterfactual query purity, finite-deadline
atomicity, explicit expiry idempotence, ineligible-block rejection, cache
mapping preservation, invalidation cleanup, and unhashed-first queue placement.

## 5. Provenance

### Runtime checkout

- Path: `/home/data/25_oyzx/Agentrix/vllm`
- Git HEAD: `2e5d72fa44e29cdae21023d6cd4de03bdba9bfbd`
- Branch: `codex/forkattention-offload-adapt`
- Worktree: dirty, 63 short-status entries at validation time
- Relevant status:

  ```text
   M vllm/v1/core/block_pool.py
  ?? tests/v1/core/test_hard_kv_lease.py
  ```

- Relevant tracked patch SHA256:
  `0cdee843e58cde0261c870f45ead4bd3a2a254e2040c774d3030af5f9f00ff1d`

### Source hashes

```text
dba40a26647d0b0eddaf04dd1dc2388d2ce82646448b8441865fe5650a66caa0  vllm/v1/core/block_pool.py
61382467eaf26672e560216834e8b01043201b8d1ee971f02d69b718583e9518  tests/v1/core/test_hard_kv_lease.py
9546037429d6b30d237e22670c54a488d47e99d465f411eeec2a35dd2ddff017  P0 protocol v1
2ee9f7602fa4900481a633e0e50f6724782d79b119ad4f0f6c5cdcee79794c56  amendment v1.1
bb032c7e8ddbe69f1debcd3fc25bbeb479acaa592440610d8c73b7d537374694  amendment v1.2
3b32903cd8816eff6400f89b11e920a21e89ac602396e6ca4dd46ee4f79a9f4f  amendment v1.3
74200236362e2580bc4c8ab42933323a4aab7ff7c08d55d7543b804fef546707  amendment v1.4
5be5c0c8e8eca59e6a7b1eeac197afc2df95c45eb377d3945ce3e256f0827384  amendment v1.5
```

The ML-TTL tree is untracked in its parent checkout at HEAD
`089b122770af81dbca40b63f23de344902fdb432` on branch `kv-offloading`.
This provenance limitation is disclosed and remains a publication-packaging
task.

### Environment

```text
OS: Linux 6.8.0-124-generic x86_64 GNU/Linux
Python: 3.12.13
pytest: 9.1.1
Torch: 2.11.0+cu130
torch.cuda.is_available(): False
Resolved block_pool import:
  /home/data/25_oyzx/Agentrix/vllm/vllm/v1/core/block_pool.py
```

Static validation also passed:

```text
.venv/bin/ruff check vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
.venv/bin/ruff format --check vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
git diff --check -- vllm/v1/core/block_pool.py tests/v1/core/test_hard_kv_lease.py
```

## 6. P0b Blocking Items

1. Call explicit expiry once per defined scheduling boundary using one decision
   timestamp; capacity getters remain side-effect free.
2. Close leases uniquely on admission, cancellation, workflow terminal,
   deadline, invalidation, and safety fallback.
3. Add bounded terminal replay protection suitable for long high-pressure runs.
4. Emit hard acquire/release records with lease ID, owner, allocation generation,
   reason, selected set, predicted `M(S)`, observed free delta, and parent event.
5. Add a side-effect-free admission result that separates KV, sequence, token,
   encoder, connector, watermark, and reservation blockers.
6. Demonstrate both a positive KV-only flip and negative cases where another
   blocker remains. Queue order must stay unchanged.
7. Record release-to-eviction behavior because normal hard release appends a
   still-cached block to the LRU tail and can extend residual cache lifetime.

E1u-0 v2, E1u-1, multi-workflow GPU runs, and ML training remain paused until
P0b passes.
